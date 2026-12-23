"""Prompts for the pruning study. Calibration and evaluation never share a prompt.

Each entry is (reasoning effort, messages, tools). The benchmark prompts are continued greedily, as the benchmark
does; the others are sampled at temperature 1, so their tokens follow the model's own distribution.
"""

import json
from pathlib import Path

Prompt = tuple[float, list[dict], list[dict] | None]

WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
        "required": ["city"],
    },
}
SEARCH = {
    "name": "search_flights",
    "description": "Search flights between two airports",
    "parameters": {
        "type": "object",
        "properties": {
            "from": {"type": "string"},
            "to": {"type": "string"},
            "date": {"type": "string"},
            "max_price": {"type": "number"},
        },
        "required": ["from", "to", "date"],
    },
}
RUN_SQL = {
    "name": "run_sql",
    "description": "Run a read-only query on the orders database",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
}

EVAL = {
    "cpp-ring": (
        0.9,
        "Write a lock-free single-producer single-consumer ring buffer in C++20 and explain the memory orders.",
    ),
    "js-debounce": (
        0.0,
        "Write a TypeScript debounce function with cancel and flush, then show a React hook that uses it.",
    ),
    "go-bug": (
        0.9,
        "Why does this Go program sometimes print fewer than 10 lines? Fix it.\n\nfunc main() {\n"
        "\tfor i := 0; i < 10; i++ {\n\t\tgo func() { fmt.Println(i) }()\n\t}\n}",
    ),
    "bash": (
        0.0,
        "Write a bash script that finds the ten largest files under a directory and prints their sizes in human units.",
    ),
    "math-int": (0.9, "Evaluate the integral of x^2 * e^(-x) from 0 to infinity, and generalise it to x^n."),
    "math-mod": (0.0, "What is the remainder when 7^2025 is divided by 13? Show each step."),
    "math-geo": (
        0.9,
        "A right triangle has legs 9 and 40. Find the radius of its inscribed circle and of its circumscribed circle.",
    ),
    "logic-hats": (
        0.9,
        "Three people stand in a line, each wearing a red or blue hat. There are 3 red and 2 blue hats in total. The "
        "person at the back sees two hats, the middle one sees one, the front one sees none. The back says 'I don't "
        "know', the middle says 'I don't know'. What colour is the front person's hat and why?",
    ),
    "logic-sched": (
        0.0,
        "Ana, Ben, Cy and Di each take one shift: Monday to Thursday. Ana cannot work Monday. Ben works the day after "
        "Cy. Di works before Ana. List every valid schedule.",
    ),
    "science": (0.0, "Compare how mRNA vaccines and viral vector vaccines work, and list two trade-offs of each."),
    "essay": (0.0, "Write a reflective essay of about 300 words on why people keep old letters."),
    "poem": (0.9, "Write a sonnet about a city at four in the morning, in iambic pentameter."),
    "email": (
        0.0,
        "Draft a polite email to a landlord asking to repair a leaking tap, mentioning two earlier requests.",
    ),
    "es": (0.0, "Explica en español qué es la inflación y cómo la controla un banco central, con un ejemplo sencillo."),
    "ja": (0.0, "日本の四季について、旅行者向けに200字程度で紹介してください。"),
    "zh": (0.9, "请用中文解释什么是二分查找，并给出一个Python实现和复杂度分析。"),  # noqa: RUF001 - Chinese punctuation
    "de": (
        0.0,
        "Schreibe eine kurze Produktbeschreibung für einen faltbaren Fahrradhelm und nenne drei Verkaufsargumente.",
    ),
    "ar": (0.0, "اشرح بإيجاز أسباب ظاهرة المد والجزر في البحار."),
    "json": (
        0.0,
        "Return only JSON: an array of five fictional employees with keys id, name, email, department, salary, and "
        "skills (a list of three strings).",
    ),
    "extract": (
        0.0,
        "Extract the entities as JSON with keys people, places, dates, amounts.\n\n'On 3 March 1998 Maria Lopez sold "
        "the farm near Cordoba to Henrik Dahl for 45,000 euros; the papers were signed in Madrid two weeks later.'",
    ),
}
EVAL_TOOLS = {
    "tool-weather": (0.9, "Is it warmer in Oslo or Reykjavik right now?", [WEATHER, SEARCH]),
    "tool-sql": (
        0.0,
        "Which five customers in the table orders(customer, total, created_at) spent the most last month? Use the "
        "database.",
        [RUN_SQL],
    ),
}

CALIBRATION = {
    "c-py": (0.0, "Write a Python function that merges overlapping intervals, with type hints and three tests."),
    "c-rust": (0.9, "Implement a binary search tree with insert, contains and in-order iteration in Rust."),
    "c-java": (
        0.0,
        "Explain Java's CompletableFuture with an example that calls two services at once and joins the results.",
    ),
    "c-css": (0.0, "Write HTML and CSS for a responsive pricing table with three plans."),
    "c-math": (0.9, "How many positive divisors does 7560 have, and what is their sum?"),
    "c-stat": (
        0.0,
        "A test is 99% sensitive and 95% specific; 0.5% of people have the disease. What does a positive test mean?",
    ),
    "c-phys": (
        0.9,
        "A ball is thrown at 20 m/s at 35 degrees. Find its range and highest point, ignoring air resistance.",
    ),
    "c-puzzle": (
        0.9,
        "You have a 3 litre and a 5 litre jug. How do you measure exactly 4 litres? Is there a second way?",
    ),
    "c-hist": (0.0, "Describe how the printing press changed European politics in the sixteenth century."),
    "c-story": (0.0, "Write the opening scene of a mystery set on a night train."),
    "c-advice": (
        0.9,
        "I have been offered two jobs, one with better pay and one with better people. How should I decide?",
    ),
    "c-fr": (0.0, "Explique la différence entre la météo et le climat à un collégien."),
    "c-ko": (0.0, "김치찌개 만드는 방법을 단계별로 알려 주세요."),
    "c-pt": (0.0, "Escreva um resumo da história do Brasil no século XIX."),
    "c-ru": (0.9, "Объясни, как работает хеш-таблица, и напиши пример на Python."),
    "c-json": (
        0.0,
        "Convert to YAML and to JSON: a service named api, port 8080, two replicas, env LOG=debug and REGION=eu.",
    ),
}
CALIBRATION_TOOLS = {
    "c-tool": (0.0, "Find me a flight from Lisbon to Berlin on 2026-03-14 under 150 euros.", [SEARCH, WEATHER]),
}


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def _set(plain: dict, tools: dict) -> dict[str, Prompt]:
    out: dict[str, Prompt] = {name: (effort, _user(text), None) for name, (effort, text) in plain.items()}
    return out | {name: (effort, _user(text), specs) for name, (effort, text, specs) in tools.items()}


def benchmark() -> dict[str, Prompt]:
    prompts = json.loads(Path("bench/prompts.json").read_text())
    return {name: (0.9, _user(text), None) for name, text in prompts.items()}


def evaluation() -> dict[str, Prompt]:
    return _set(EVAL, EVAL_TOOLS)


def calibration() -> dict[str, Prompt]:
    return _set(CALIBRATION, CALIBRATION_TOOLS)


def long_context() -> dict[str, Prompt]:
    corpus = Path("bench/corpus.txt").read_text()
    return {
        "long-2k": (0.9, _user("Summarise this code.\n" + corpus[:7000]), None),
        "long-7k": (0.9, _user("Summarise this code.\n" + corpus[:20000]), None),
    }
