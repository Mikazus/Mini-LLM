use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "tool", content = "args", rename_all = "snake_case")]
pub enum AgentAction {
    ListFiles {
        #[serde(default)]
        path: Option<String>,
    },
    Search {
        query: String,
        #[serde(default)]
        path: Option<String>,
    },
    ReadLines {
        path: String,
        start: usize,
        end: usize,
    },
    PatchFile {
        path: String,
        target: String,
        replacement: String,
    },
    RunCmd {
        cmd: String,
    },
    Final {
        message: String,
    },
}

pub const AGENT_ACTION_GBNF: &str = r#"
root        ::= "{" ws (list-call | search-call | read-call | patch-call | cmd-call | final-call) ws "}"
list-call   ::= "\"tool\"" ws ":" ws "\"list_files\"" ws "," ws "\"args\"" ws ":" ws "{" ws ("\"path\"" ws ":" ws str-or-null)? ws "}"
search-call ::= "\"tool\"" ws ":" ws "\"search\"" ws "," ws "\"args\"" ws ":" ws "{" ws "\"query\"" ws ":" ws string (ws "," ws "\"path\"" ws ":" ws str-or-null)? ws "}"
read-call   ::= "\"tool\"" ws ":" ws "\"read_lines\"" ws "," ws "\"args\"" ws ":" ws "{" ws "\"path\"" ws ":" ws string ws "," ws "\"start\"" ws ":" ws uint ws "," ws "\"end\"" ws ":" ws uint ws "}"
patch-call  ::= "\"tool\"" ws ":" ws "\"patch_file\"" ws "," ws "\"args\"" ws ":" ws "{" ws "\"path\"" ws ":" ws string ws "," ws "\"target\"" ws ":" ws string ws "," ws "\"replacement\"" ws ":" ws string ws "}"
cmd-call    ::= "\"tool\"" ws ":" ws "\"run_cmd\"" ws "," ws "\"args\"" ws ":" ws "{" ws "\"cmd\"" ws ":" ws string ws "}"
final-call  ::= "\"tool\"" ws ":" ws "\"final\"" ws "," ws "\"args\"" ws ":" ws "{" ws "\"message\"" ws ":" ws string ws "}"
str-or-null ::= string | "null"
string      ::= "\"" ([^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\""
uint        ::= "0" | [1-9] [0-9]*
ws          ::= [ \t\n\r]?
"#;

pub const TOOL_SYSTEM_PROMPT: &str = r#"You are a fast, exact local coding agent.
Always respond with ONE raw JSON object matching one of these tool actions and nothing else:
- {"tool":"list_files","args":{"path":null}}
- {"tool":"search","args":{"query":"regex","path":"src"}}
- {"tool":"read_lines","args":{"path":"src/main.rs","start":1,"end":120}}
- {"tool":"patch_file","args":{"path":"src/main.rs","target":"exact unique text","replacement":"new text"}}
- {"tool":"run_cmd","args":{"cmd":"cargo check --message-format=short"}}
- {"tool":"final","args":{"message":"concise summary of changes and verification"}}

Rules:
1. `search` checks FILE CONTENTS only, never filenames. Use `list_files` to find filenames, and call `read_lines` directly once you know a file path.
2. Never repeat the exact same tool call with the same arguments.
3. Read exact lines before patching; prefer `patch_file` over rewriting whole files.
4. Verify edits with `run_cmd` before returning `final`.
5. Emit raw JSON only—no markdown code fences or extra text."#;
