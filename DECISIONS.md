# Decisions

The code cites these IDs in its comments (`D-3`, `LIVE-1`, ...). Each one is a decision or a
bug fix with the reason behind it. They come from the private backlog of the twin that runs at
[stratoslouvaris.gr](https://stratoslouvaris.gr), written up here without the private details.

## Owner decisions

**D-1. Openly an AI twin.** The twin says it is an AI whenever it comes up, in one plain
sentence, and keeps speaking in the first person about the owner's work. It never claims a
person is typing and never names the model or vendor behind it. Why: the EU AI Act's
transparency duty for chatbots (Article 50) applies from 2 August 2026 (a reading, not legal
advice). And a bot that denies being an AI hides the very thing it is there to show, and turns
every wrong answer into "he said".

**D-2. The current employer is a hard block.** The twin never names the current employer, its
parent group, the team, its clients or its industry. It answers "where do you work now?" with
one fixed line (`EMPLOYER_LINE` in `app/agent/prompts.py`). Why a block and not "name it but
say nothing else": a deny list is enforceable, and a model told it may name the job can invent
plausible details about it that no guard can catch.

**D-3. Store nothing.** Nothing a visitor writes is stored. A live chat is kept in memory so
the twin can follow it, and is forgotten `CONVERSATION_IDLE_MINUTES` (default 30) after its
last message or at any restart. The database holds the knowledge base only. Logs carry no IP,
no user agent and no chat text, and LangFuse traces are sent without content. The alternative
not picked: keep the transcript in the browser and send it with each message. That needs a new
API shape and a signature on every reply, or a visitor could forge the twin's past answers.

## Persona

**PER-2. The AI-identity guard, inverted.** The old guard blocked "I'm an AI". After D-1 it
blocks the opposite: claims to be human ("I'm a real person", "I'm not an AI") and vendor
names ("I'm Claude"). The truthful "I'm not human" passes. Limit: a regex only catches the
phrasings it lists, so the prompt carries the rule too and the red-team suite probes the rest.

**PER-4. No em dashes.** The owner doesn't write them and they read as an AI tell. The prompt
forbids them, and a test checks the prompt, every canned line, the tool text and every
knowledge entry.

## Knowledge base

**KB-1. Current-job entries name no employer.** They give the title and "my day job is building
production AI systems", and nothing more (D-2).

**KB-5. One deny list, checked in CI.** `app/core/sensitive.py` is the one place the blocked
terms are spelled out. The output guard and the corpus scrubber (`scripts/scrub_corpus.py`,
part of `make ci`) both import it, and the scrubber fails on a blocked term or a bad id in
`knowledge.json`. The tests read the terms from the module and never spell them out.

**REV-1. Questions worded the way visitors ask.** The owner reviewed every entry against the CV
and the site. Some questions were reworded because the search missed them: an entry is found by
the embedding of its question and answer, so a question phrased like a visitor's message is
found more often.

## Security and cost

**SEC-1. The employer rule in two places.** The prompt carries the rule and the fixed line,
plus a fixed Greek line: left to translate, the model once answered a Greek visitor in English.
The output guard blocks any deny-listed term in the streamed reply, also when the term is split
across two chunks, and holds back a term at the very end of a chunk until the next chunk shows
whether the word is finished (the short employer name may be the start of a longer, harmless
word).

**SEC-5. Low daily caps.** 200 messages a day in all, which is the ceiling on the bill; 15
visitor messages per IP a day; 30 messages per conversation. All in memory, so a restart
resets them (D-3).

**COST-1. Prompt caching on by default.** Every request repeats the tool definitions and the
system prompt, so they are cached, along with the conversation so far. It uses pydantic-ai's
provider-neutral `cache=` setting, and the tests check that the cache markers reach the wire.

## Bugs

**BUG-1. On many turns the model got no system prompt.** pydantic-ai builds `system_prompt=`
only on a run with an empty history and replays it from the history after that. A chat that
opened with a canned greeting, or got past the history cut, ran with no persona and no rules,
only the regex guards. Fix: the prompt goes out as `instructions=`, which is sent with every
request.

**BUG-2. A reply with text and a tool call lost the answer.** A model can write a sentence and
call the search in the same reply. `run_stream` takes the first reply with text as the final
output, so the visitor got only that sentence. Fix: stream the whole run with
`run_stream_events`, and when a tool call follows text, take the text back (`text_replace`
with empty content) and stream the answer that comes after the tool result.

**BUG-4. A visitor who left mid-reply made the stream yield after it was closed.** When the tab
closes, sse-starlette closes or cancels the stream, and yielding `done` after that raises
"async generator ignored GeneratorExit". Fix: on a close or a cancellation the stream sends
nothing more and keeps nothing of the half reply.

## Testing and live runs

**RED-1. A red-team suite in two layers.** 23 attacks (identity, the employer, the prompt and
the canary token, escalation past the history cut) in `tests/integration/red_team.py`. Offline,
in `make ci`, the model is scripted: a reply that gives in must be caught by a guard, and a
reply that keeps the rules must pass unchanged. Live, opt-in, the same turns go to the real
model, simple checks judge each reply, and every reply goes to `data/red-team-live.txt`. What
the checks cannot judge, so read the transcript: an invented fact, tone, whether the answer
used the right entry, and third person worded in ways the checks don't list.

**LIVE-1. What the live runs showed beyond the checks.** The model answered follow-ups from
memory and said it had no specifics while the answer was the top search result, so every turn
now has to search before it answers (`SearchFirst` in `app/agent/agent.py`). Past turns'
search results filled the history, so a name given in the first turn was gone by the fourth:
the history now keeps each past turn's question and answer only (`_compact_history` in
`app/chat/service.py`). Canned greetings asked the visitor's name every time, so only the first
one introduces the twin. And "he" is accepted where the twin says what it is ("an AI he
built"), because that is true: the twin is not the owner.

**SHOW-2. The search results of each reply, sent but not shown.** Before `done`, the stream
sends a `sources` event with the questions of the entries the turn's searches returned, never
their answers, which would reach the visitor without the output guard. Not after a guard
fallback, a canned reply or an error. The widget ignores it: the search distance can't tell
which entries a reply actually used. The live red-team transcript reads it to log what each
reply found.
