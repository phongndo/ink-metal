// The model's chat format: chat_template.jinja for the prompt, and the same message structure in what the model writes.
#pragma once
#include "json.hpp"
#include "tokenizer.hpp"
#include <functional>
#include <string>
#include <vector>

struct ToolCall {
    std::string id, name;
    json::Object args;
};
struct Message {
    std::string role;
    std::vector<std::string> content; // each part becomes a message of its own in the prompt
    std::string reasoning, name, tool_call_id = {};
    std::vector<ToolCall> calls = {};
};
struct Chat {
    std::vector<Message> messages;
    json::Array tools = {}; // definitions as in the OpenAI API
    double effort = 0.9;    // how much to think, from 0 to 0.99
};

// "none" to "max", or a number.
double parse_effort(const json::Value& effort);
// Reads `messages`, `tools` and `reasoning_effort` of a chat completion request. Throws what is wrong with it.
Chat parse_chat(const json::Value& request);
// The prompt as tokens. Only the template itself makes special tokens; text from the chat never does.
std::vector<uint32_t> render(const Tokenizer& tokenizer, const Chat& chat);

struct Event {
    enum Kind : uint8_t { Reasoning, Text, Call } kind;
    std::string text; // for Call, what the model wrote
    ToolCall call = {};
};

// Turns the tokens of an answer into reasoning, text and tool calls while they arrive.
class OutputParser {
public:
    OutputParser(const Tokenizer& tokenizer, std::function<void(const Event&)> on_event)
        : tokenizer_(tokenizer), decoder_(tokenizer), on_event_(std::move(on_event)) {}
    // False once the model has ended its turn.
    bool feed(uint32_t id);
    // Hands out what is left. For an answer that stops early.
    void finish() { close(); }
    bool reasoning() const { return state_ == State::Reasoning; }

private:
    // Header is everything outside a message body, such as the name of the tool to call.
    enum class State : uint8_t { Header, Reasoning, Text, Call };
    void emit(std::string text);
    void close();

    const Tokenizer& tokenizer_;
    StreamDecoder decoder_;
    std::function<void(const Event&)> on_event_;
    State state_ = State::Header;
    std::string held_; // the header or tool call so far
};
