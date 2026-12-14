# `tts_bluemagpie_v2`

`tts_bluemagpie_v2` is a media plugin for `mlx-serve` that serves BlueMagpie-TTS V2. `/v1/audio/speech`
synthesizes Taiwan Mandarin from text, with English words and Tâi-lô passages in it. The output is one
16 kHz mono 16-bit PCM WAV.

The pack is claimed by its `model_type` alone: `config.zig` answers `.by_type` for
`"model_type": "bluemagpie_tts_v2"` and nothing else, and `plugin.json` takes no gate model. Nothing
built in serves this family, and a pack of another family that states this type is refused at parse
by its missing fields. `renderer.safetensors` is the file whose presence makes the pack complete.
`tools/convert_pack.py` writes the pack's `config.json`, `vocab.json` and weight files from the gated
`OpenFormosa/BlueMagpie-TTS-v2` bundle and the Barbet release; the `tools/pack_*.py` scripts write
the tables. The plugin needs mlx-serve 26.11.4 or later.

The chain is the reference's: pkuseg's character CRF and its postag pass for words, the Mandarin
dictionary and G2P FST, the English lexicon with its letter-to-phone n-best head, the Tâi-lô tables,
the frozen Barbet text encoder, the timing model on a 100 Hz grid, the flow renderer with
classifier-free guidance, the semantic VAE decoder and the AudioSeal watermark. The weights are read
as the pack stores them. A missing or unreadable pack file is refused by name, with a `log.err` line,
and never falls back.

The released weights are gated, so the plugin ships no fixture. `scripts/build.sh tts_bluemagpie_v2`
runs the MLX-free tests, then builds the dylib; `scripts/check.sh tts_bluemagpie_v2 --model <pack dir>`
runs the conformance suite and the parse against a pack.

## Request fields

The body is one flat JSON object. `model` and `stream` are the host's keys and are not read here.
Anything else is refused by name, and so is a present field of the wrong JSON type.

| Field | Default | Refused by name when |
|---|---|---|
| `input` (or `text`) | required | absent; empty; more than 1000 code points |
| `description` (or `instruction`, `instructions`) | none | two of the three names; not a string; more than 200 code points |
| `seed` | 0 | not a non-negative whole number |
| `steps` | 8 | not a number, not a whole number, below 1, or above 64 |
| `cfg` | 2.5 | not a single number; 0 or less; above 20 |
| `rate` | 1.0 | not a number, or outside 0.5 to 2.0 |
| `max_chars` | 60 | not a whole number in 1 to 200 |
| `no_reference` | `anchor` | not `anchor`, `prior` or `none` |
| `duration` | none | not a number, 0 or less, or above 300 s |
| `fit` | `auto` | not `auto`, `fill` or `max` |
| `tail_guidance` | `"1.0:0.2"` | not a string, not `off` or `none`, or not `scale:seconds` with the scale in (0, 20] and the seconds in 0 to 5 |
| `end_pause` | 0.3 | not `off` or `none`, not a number, or outside 0 to 10 s |
| `speed` | 1.0 | not a number, or any value but 1.0 |
| `response_format` | `wav` | any value but `wav` |
| `voice`, `ref_audio`, `ref_text`, `reference`, `continuity`, `prompt`, `embedding`, `tempo` | — | always: this plugin does not run the reference's recording path |

A key outside the table and the host's two is refused with its own name. `description` is the voice
described in words; an empty one is no description. `seed` seeds the flow noise and the voice prior.
`rate` is the speaking rate. `cfg` is the flow guidance and takes no schedule. `duration` is the
exact output length: shorter output is padded with silence, and speech that overflows it is kept
whole. `fit` decides how chunks share a `duration` window: `fill` always, `max` only when the natural
total is longer, `auto` when the natural total is at least 80 % of it. `tail_guidance` is flow
guidance on the last seconds before each pause and before the end of a chunk. `end_pause` is the
least silence after the last phone of a chunk. `max_chars` caps a chunk; chunks break at sentence and
pause marks within it, and `{@..s}` cues are hard cuts.

    curl -s -H 'Content-Type: application/json' \
      --data '{"model":"<pack>","input":"你好","no_reference":"prior"}' \
      localhost:11234/v1/audio/speech -o out.wav

## Control markup

Text takes inline control spans and standalone events. A span is `[text]{attributes}`; spans may
nest. An attribute is one of:

- a duration, `[你好]{1.2s}`;
- a rate, `[你好]{x0.8}`, from 0.3 to 3;
- emphasis, `[好]{重}` (or `!`, `！`, `emph`; `重重`, `!!`, `！！`, `emph2` for two levels);
- a forced reading, `[行]{hang2}` in pinyin or `[行]{ㄏㄤˊ}` in zhuyin, one per syllable;
- a Tâi-lô reading, `[你好]{台:tsi̍t-khùn-á}` (the prefix is `台:`, `臺:`, `台羅:`, `臺羅:` or `tl:`);
- `=...`, a say-as replacement, which holds the span together and changes no reading.

A standalone event is a pause, `{0.5s}`, or a cue, `{@3.2s}` or `{@3.2-5.0s}`; cue times must
increase. Two pronunciation spans may not overlap. In plain text `12.5%` becomes `百分之12點五`, and
a two-digit or longer integer is read by the pack's number-reading head.
Digits inside Chinese text, Latin letters and punctuation follow the reference's own rules; an input
the reference raises on is refused with its wording.

## Languages

- Taiwan Mandarin, the default.
- English words inside Mandarin text, when the pack carries the English lexicon (`english`) and the
  letter-to-phone head (`g2p_head`) for a word no table holds. A pack without the lexicon refuses
  Latin letters by name.
- Tâi-lô: a text that begins with `[台語]` (leading spaces allowed) is read as Taiwanese, and the
  pack's phrase table must hold each sentence; one it does not hold is refused, never translated
  over the network. Tâi-lô readings inside a Mandarin sentence go in a `[..]{台:...}` span. Both need
  the pack's Tâi-lô rows.

## Voice

There is no reference audio. `no_reference` picks the conditioning:

- `anchor`, the default: the first chunk is rendered once with tail guidance and end pause off, its
  CAM++ embedding becomes the voice of every chunk.
- `prior`: a 192-d speaker embedding is sampled from the pack's voice prior (32 Euler steps,
  guidance 2.0, temperature 0.6, the noise from `seed`). A pack without the prior refuses it.
- `none`: no voice embedding.

## Measured

Hardware: Apple M1 Max, 64 GiB, macOS 26. ReleaseFast build. Pack: the V2 MLX pack converted from
`OpenFormosa/BlueMagpie-TTS-v2`, 4,791,630,386 bytes on disk. Each row is one request through the
plugin's own `load` then `step`, at the default body (8 steps, `cfg` 2.5) and the default voice, and
the peak is MLX's above the 2,267 MiB base after the load.

| Request | Audio | Step wall | MLX peak over the base | Bill |
|---|---|---|---|---|
| `你好` | 17,600 samples, 1.10 s | 766 ms | 6,217 MiB | 2.207 GB |
| `你好`, `"no_reference":"prior"` | 15,680 samples, 0.98 s | 570 ms | 6,003 MiB | — |
| 40 characters | 132,800 samples, 8.30 s | 6,239 ms | 17,540 MiB | 30.10 GB |
| 100 characters | refused before any GPU work | — | — | — |

The 40-character text is `今天天氣真好，我們一起去公園散步，然後回家吃晚餐，再看一部電影，最後早點休息吧。`
A dash is a quantity not measured. The 100-character request is refused by name before any GPU work,
with the log line `request: needs 74139741296 B, the machine grants 65283293184 B`; the grant is the
machine's `gpu_working_set`.

The load bills 5,026,511,410 B, peaks at 2,669,674,496 B and takes 0.92 to 1.07 s (923 to 936 ms
through the plugin's `load`). One chunk at the default body holds 1.65 to 1.70 GB per audio second and
takes about 0.40 to 0.75 s of wall per audio second.

Parity with the torch reference on the real weights, as the maximum absolute difference: timing,
score and flow heads 5.7e-6, 5.7e-6 and 6e-6; the iSTFT decoder at most 1.22e-4; the full engine
output 2.02e-5; the watermark 2.5e-7. The Barbet encoder is 1.44 from the torch bf16 weights (bf16
rounding) and about 1e-6 from their f32. The text front end matches the reference's own fixtures
exactly on the corpus.

## Not measured

- The host's own overhead around `step`.
- The reference's speed on another runtime, as a comparison.
- 8-bit or any other quantized pack; the plugin serves the pack as converted.
- Requests over the machine's grant, longer than the refusal above.
- Audio quality, by listening or by ASR, at this build.

## Not supported

- Reference audio, cloning and the reference's recording path: the fields above are refused by name.
- An anchored renderer (`"anchor": true` in `config.json`): refused at load, the layout is not ported.
- Streaming chunk delivery. The response is one WAV.
- `speed` other than 1.0, and any `response_format` but `wav`.
- `[台語]` text when the pack has no Tâi-lô rows, and a `[台語]` sentence its phrase table lacks.
- Latin letters when the pack carries no English part.
- `[text]{=...}`: parsed and it holds the span together, but it changes no reading.
