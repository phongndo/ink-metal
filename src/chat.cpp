#include "chat.hpp"
#include <array>

using json::Value;
using Error = std::runtime_error;

double parse_effort(const Value& effort) {
    static constexpr std::array<std::pair<std::string_view, double>, 7> names{
        {{"none", 0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7}, {"high", 0.9}, {"xhigh", 0.99}, {"max", 0.99}}};
    if (const auto* name = effort.as<std::string>()) {
        for (const auto& [n, value] : names)
            if (n == *name) return value;
        throw Error("unknown reasoning effort: " + *name);
    }
    const double value = effort.number("reasoning_effort");
    if (!(value >= 0 && value <= 0.99)) throw Error("reasoning effort must be from 0 to 0.99");
    return value;
}

namespace {
// A string member, or "" when it is missing or null.
std::string text_of(const Value& object, const char* key) {
    const Value* v = object.find(key);
    return !v || v->null() ? "" : v->get<std::string>(key);
}

std::vector<std::string> parse_content(const Value& content) {
    if (const auto* s = content.as<std::string>()) return {*s};
    std::vector<std::string> parts;
    if (content.null()) return parts;
    for (const Value& part : content.get<json::Array>("content")) {
        if (const auto* s = part.as<std::string>()) {
            parts.push_back(*s);
            continue;
        }
        part.get<json::Object>("content part");
        const Value* type = part.find("type");
        const std::string kind = type ? type->get<std::string>("content part type") : "text";
        if (kind.find("image") != kind.npos) throw Error("image input is not supported: this engine only reads text");
        if (kind.find("audio") != kind.npos) throw Error("Inkling 2 does not accept audio input");
        if (kind != "text" && kind != "input_text") throw Error("unsupported content part type: " + kind);
        const Value* text = part.find("text");
        const auto* s = text ? text->as<std::string>() : nullptr;
        parts.push_back(s ? *s : "");
    }
    return parts;
}

ToolCall parse_call(const Value& v) {
    const Value& function = v.at("function");
    ToolCall call{text_of(v, "id"), function.at("name").get<std::string>("tool call name"), {}};
    if (const Value* args = function.find("arguments"); args && args->truthy()) {
        // The API sends the arguments as JSON in a string.
        const auto* s = args->as<std::string>();
        call.args = (s ? json::parse(*s) : *args).get<json::Object>("tool call arguments");
    }
    return call;
}

Message parse_message(const Value& v) {
    Message m{v.at("role").get<std::string>("role"),
              {},
              text_of(v, "reasoning_content"),
              text_of(v, "name"),
              text_of(v, "tool_call_id")};
    if (m.role == "developer") m.role = "system";
    if (m.role != "user" && m.role != "assistant" && m.role != "system" && m.role != "tool")
        throw Error("unknown message role: " + m.role);
    if (const Value* calls = v.find("tool_calls"); calls && calls->truthy() && m.role == "assistant")
        for (const Value& c : calls->get<json::Array>("tool_calls")) {
            m.calls.push_back(parse_call(c));
            if (!m.name.empty() && m.name != m.calls.back().name)
                throw Error("assistant name " + m.name + " does not match its tool call " + m.calls.back().name);
        }
    if (const Value* content = v.find("content")) {
        const auto* s = content->as<std::string>();
        const bool nothing = s && s->empty() && m.role == "assistant" && (!m.calls.empty() || !m.reasoning.empty());
        if (!nothing) m.content = parse_content(*content);
    }
    return m;
}

// Builds the prompt. Encodes the text between two special tokens in one go, as the reference does.
class Prompt {
public:
    explicit Prompt(const Tokenizer& tokenizer) : tokenizer_(tokenizer) {}
    Prompt& special(std::string_view name) {
        flush();
        ids_.push_back(tokenizer_.special(name));
        return *this;
    }
    Prompt& text(std::string_view s) {
        text_ += s;
        return *this;
    }
    std::vector<uint32_t> take() {
        flush();
        return std::move(ids_);
    }

private:
    void flush() {
        tokenizer_.encode(text_, ids_);
        text_.clear();
    }
    const Tokenizer& tokenizer_;
    std::vector<uint32_t> ids_;
    std::string text_;
};

std::string declare(const json::Array& tools) {
    json::Array specs;
    for (const Value& tool : tools) {
        const Value* inner = tool.find("function");
        const Value& function = inner ? *inner : tool;
        const auto pick = [](const Value& from, const char* key, const Value& otherwise) {
            const Value* v = from.find(key);
            return v && v->truthy() ? *v : otherwise;
        };
        specs.emplace_back(json::Object{{"description", pick(function, "description", "")},
                                        {"name", function.at("name")},
                                        {"parameters", pick(function, "parameters", json::Object{})},
                                        {"type", pick(tool, "type", "function")}});
    }
    return json::dump(specs, true);
}

std::string call_text(const ToolCall& call) {
    // The template sorts the arguments by name, but nothing inside them.
    json::Object args = call.args;
    std::ranges::sort(args, {}, [](const auto& m) -> const std::string& { return m.first; });
    return json::dump(json::Object{{"name", call.name}, {"args", std::move(args)}});
}
} // namespace

Chat parse_chat(const Value& request) {
    Chat chat;
    for (const Value& m : request.at("messages").get<json::Array>("messages"))
        chat.messages.push_back(parse_message(m));
    if (const Value* tools = request.find("tools"); tools && !tools->null()) {
        chat.tools = tools->get<json::Array>("tools");
        for (const Value& t : chat.tools) {
            const Value* f = t.find("function");
            (f ? *f : t).at("name").get<std::string>("tool name");
        }
    }
    if (const Value* effort = request.find("reasoning_effort"); effort && !effort->null())
        chat.effort = parse_effort(*effort);
    return chat;
}

std::vector<uint32_t> render(const Tokenizer& tokenizer, const Chat& chat) {
    Prompt out(tokenizer);
    if (!chat.tools.empty())
        out.special("<|message_system|>")
            .text("tool_declare")
            .special("<|content_xml|>")
            .text(declare(chat.tools))
            .special("<|end_message|>");
    bool effort_done = false;
    const auto effort = [&] {
        if (std::exchange(effort_done, true)) return;
        out.special("<|message_system|>").special("<|content_text|>").text("Thinking effort level: ");
        out.text(chat.effort == 0 ? "0" : json::repr(chat.effort)).special("<|end_message|>");
    };
    for (const Message& m : chat.messages) {
        if (m.role != "system") effort();
        const char* role = m.role == "user"        ? "<|message_user|>"
                           : m.role == "assistant" ? "<|message_model|>"
                           : m.role == "tool"      ? "<|message_tool|>"
                                                   : "<|message_system|>";
        std::string name = m.role == "tool" || m.role == "assistant" ? m.name : "";
        if (m.role == "tool" && name.empty() && !m.tool_call_id.empty())
            // Like the template, this repeats the name if several calls have this id.
            for (const Message& other : chat.messages)
                for (const ToolCall& c : other.calls)
                    if (c.id == m.tool_call_id) name += c.name;
        const auto message = [&](std::string_view kind, std::string_view text) {
            out.special(role).text(name).special(kind).text(text).special("<|end_message|>");
        };
        if (m.role == "assistant" && !m.reasoning.empty()) message("<|content_thinking|>", m.reasoning);
        for (const std::string& part : m.content) message("<|content_text|>", part);
        for (const ToolCall& c : m.calls)
            out.special(role)
                .text(c.name)
                .special("<|content_invoke_tool_json|>")
                .text(call_text(c))
                .special("<|end_message|>");
        if (m.role == "assistant") out.special("<|content_model_end_sampling|>");
    }
    effort();
    return out.take();
}

bool OutputParser::feed(uint32_t id) {
    if (!tokenizer_.is_special(id)) {
        emit(decoder_.feed(id));
        return true;
    }
    const std::string_view name = tokenizer_.bytes(id);
    const bool text = name == "<|content_text|>" || name == "<|content_xml|>",
               call = name == "<|content_invoke_tool_json|>";
    if (text || call || name == "<|content_thinking|>") {
        if (state_ == State::Header)
            decoder_.finish();
        else
            close();
        held_.clear(); // the name of the recipient; a call repeats it
        state_ = text ? State::Text : call ? State::Call : State::Reasoning;
        return true;
    }
    const bool message = name == "<|message_model|>" || name == "<|end_message|>";
    // The model never writes for another role, so that ends its turn too.
    const bool end =
        name == "<|content_model_end_sampling|>" || name == "<|endoftext|>" || name.starts_with("<|message_");
    if (message || end) close();
    return message || !end;
}

void OutputParser::emit(std::string text) {
    if (text.empty()) return;
    if (state_ == State::Header || state_ == State::Call)
        held_ += text;
    else
        on_event_({state_ == State::Reasoning ? Event::Reasoning : Event::Text, std::move(text)});
}

void OutputParser::close() {
    emit(decoder_.finish());
    Event event{Event::Text, std::exchange(held_, {})};
    if (std::exchange(state_, State::Header) == State::Call) {
        try {
            const Value v = json::parse(event.text);
            event.call = {"", v.at("name").get<std::string>("name"), v.at("args").get<json::Object>("args")};
            event.kind = Event::Call;
        } catch (const Error&) { // show a broken call as text instead of hiding it
            event.kind = Event::Text;
        }
    }
    if (!event.text.empty()) on_event_(event);
}
