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
the tables. The plugin needs mlx-serve 26.11.4 or later; 26.12.2 and 26.12.4 served it here.

The chain is the reference's: pkuseg's character CRF and its postag pass for words, the Mandarin
dictionary and G2P FST, the English lexicon with its letter-to-phone n-best head, the Tâi-lô tables,
the frozen Barbet text encoder, the timing model on a 100 Hz grid, the flow renderer with
classifier-free guidance, the semantic VAE decoder and the AudioSeal watermark. The weights are read
as the pack stores them. A missing or unreadable pack file is refused by name, with a `log.err` line,
and never falls back.

The released weights are gated, so the plugin ships no fixture. `scripts/build.sh tts_bluemagpie_v2`
runs the MLX-free tests, then builds the dylib; `scripts/check.sh tts_bluemagpie_v2 --model <pack dir>`
runs the conformance suite and the parse against a pack.

## Building a pack

No repository holds a pack, so build one. `hf download` needs a token that the gate of
`OpenFormosa/BlueMagpie-TTS-v2` admits. The commands below built the pack of the `Measured`
section. `W` is a scratch directory, `T` the `tools/` of this folder and `P` the pack directory.

    hf download OpenFormosa/BlueMagpie-TTS-v2 --revision 7b54570fb8b4b06a77b065fb71a3a970d1f6a8a0 --local-dir $W/torch
    hf download OpenFormosa/barbet-1b-structured-sft --revision 25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521 --local-dir $W/barbet
    echo 25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521 > $W/barbet/resolved_commit.txt
    git init $W/repo && git -C $W/repo remote add origin https://github.com/OpenFormosa/BlueMagpie-TTS-v2.git
    git -C $W/repo fetch --depth 1 origin 458703a48557e323c15956ba1819e5e9877a9567
    git -C $W/repo worktree add --detach $W/ref 458703a48557e323c15956ba1819e5e9877a9567
    uv venv --python 3.12 $W/.venv
    uv pip install --python $W/.venv/bin/python torch safetensors numpy dragonmapper spacy-pkuseg==1.0.2 hanziconv transformers tokenizers
    uv pip install --python $W/.venv/bin/python --target $W/py-onnx onnx
    PY=$W/.venv/bin/python; PKG=$W/.venv/lib/python3.12/site-packages; B=$W/torch; M=$B/third_party/mfa_mandarin
    export BLUEMAGPIE_V2_REPO=$W/ref
    PKUSEG_HOME=$W/pkuseg-home $PY -c "from spacy_pkuseg import config; from spacy_pkuseg.download import download_model; [download_model(config.model_urls[n], config.pkuseg_home, config.model_hash[n], progress=False) for n in ('spacy_ontonotes', 'postag')]"
    $PY $T/pack_elasticity.py $P/tables --bundle $B
    $PY $T/pack_english.py $P/tables/english --bundle $B
    $PY $T/pack_mandarin.py --bundle $B --out $P/tables/mandarin
    $PY $T/pack_pkuseg.py $P/tables/pkuseg --home $W/pkuseg-home --pkg $PKG
    $PY $T/pack_rec.py $P/tables/rec --bundle $B
    $PY $T/pack_taiwanese.py $P/tables/taiwanese --bundle $B
    $PY $T/pack_g2p_zh.py $P/tables/g2p_zh --repo $W/ref --model-dir $M/g2p/mandarin_taiwan_mfa --acoustic $M/acoustic/meta.json
    PYTHONPATH=$W/py-onnx $PY $T/convert_pack.py $B --barbet $W/barbet --out $P

Four things that the docstrings leave out:

- `convert_pack.py` runs the code of the reference to compute `vocab.json`, so it needs a checkout
  of the reference in `BLUEMAGPIE_V2_REPO`. `pack_g2p_zh.py` takes the checkout as `--repo`.
  Without it, its sidecar records an empty revision.
- The Barbet folder holds `resolved_commit.txt` with the sha of its revision. The loader of the
  reference reads it.
- Python is 3.12. `pack_pkuseg.py` writes tables that the reference made with Python 3.12 and
  Unicode 15.0, as its docstring says.
- The last command runs `convert_pack.py`, and it needs `onnx` for `campplus.onnx` only. The
  other arguments replace defaults that name directories of another machine.

The pkuseg models come from the downloader of their package, which checks the hash of each zip it
downloads. The result holds 56 files and 4,791,632,491 bytes. `mlx-serve` finds it at
`<model dir>/<org>/<name>`.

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
| `tail_guidance` | `"1.0:0.2"` (none for a `[台語]` request) | not a string, not `off` or `none`, or not `scale:seconds` with the scale in (0, 20] and the seconds in 0 to 5 |
| `end_pause` | 0.3 (none for a `[台語]` request) | not `off` or `none`, not a number, or outside 0 to 10 s |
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
`OpenFormosa/BlueMagpie-TTS-v2`, 56 files, 4,791,632,103 bytes on disk. Each row is one request
through the plugin's own `load` then `step`, at the default voice; the default body is 8 steps and
`cfg` 2.5. The peak is MLX's during `step` above the 2.38 GB that stay resident after the load, and
the bill is what the plugin reports for the request. One run per row.

| Request | Audio | Step wall | MLX peak | Bill |
|---|---|---|---|---|
| `你好` | 16,000 samples, 1.00 s | 0.83 s | 2.54 GB | 2.955 GB |
| `你好`, `"no_reference":"prior"` | 15,040 samples, 0.94 s | 0.68 s | 2.50 GB | 2.955 GB |
| 40 characters | 136,960 samples, 8.56 s | 2.43 s | 4.38 GB | 7.378 GB |
| `台` 100 times | 216,320 samples, 13.52 s | 3.37 s | 4.41 GB | 10.266 GB |
| 420 characters | 1,572,480 samples, 98.28 s | 14.1 s | 6.00 GB | 14.747 GB |
| 400 characters, `max_chars` 200, `steps` 30 | 874,880 samples, 54.68 s | 30.0 s | 8.90 GB | 28.803 GB |
| 1000 characters, `max_chars` 200, `steps` 30 | 2,187,200 samples, 136.70 s | 63.0 s | 8.90 GB | 37.205 GB |

The 40-character text is `今天天氣真好，我們一起去公園散步，然後回家吃晚餐，再看一部電影，最後早點休息吧。`;
the other long rows repeat a short phrase up to their length. Every row's peak is under its bill:
0.86 of it at the worst and 0.24 on the last row. The last row is the longest request the fields
allow, and its bill is 57 % of this machine's 65.3 GB grant. A request whose bill is past the grant
is refused before any GPU work: the 420-character row under an 8 GB grant answers `unsupported`,
"the request is past this machine's memory", with the log line `request: needs 14747301680 B, the
machine grants 8388608000 B`. The grant is the machine's `gpu_working_set`.

The load bills 5,026,513,127 B and takes 0.95 to 1.24 s (949 to 1242 ms through the plugin's `load`,
eight runs). From 40 characters up, the default body takes 0.14 to 0.28 s of wall per audio second;
with `steps` 30 and 200-character chunks, 0.46 to 0.55 s. `zig build measure-step -Doptimize=ReleaseFast`
builds `zig-out/bin/measure-step`; `measure-step <pack dir> <body json> [grant MiB]` prints one row.

Through `mlx-serve` 26.12.4 with the plugin installed, the first request after the load answers in
0.84 s (`你好`, 1.00 s of audio), the same request again in 0.52 s, and the 40-character text in
2.10 s (8.56 s of audio), HTTP overhead and the WAV included. Whisper large-v3-turbo (mlx) reads
back the WAVs the server returned: the five Mandarin lines with 2 of 83 characters otherwise (a
Taiwanese word inside a Mandarin sentence, heard as two other characters) and the English line
exactly. The Taiwanese lines are not scored: Whisper writes Taiwanese as Mandarin sound-alikes or
paraphrases.

Parity with the torch reference (`OpenFormosa/BlueMagpie-TTS-v2` at `458703a`, run on the CPU), as
the maximum absolute difference on the fixtures of real weights: timing head 6.2e-6, score encoder
5.7e-6, flow renderer 6.3e-6, iSTFT decoder 1.2e-4, CAM++ 2.3e-5, watermark 9e-7. The Barbet encoder
is the one part that does not meet the reference at floating-point rounding: its states are 1.0 to
1.4 from torch's bf16 states and 1.1 to 2.7 from its float32 states (cosine 0.997 to 0.9997), where
the reference's own bf16 and float32 states are 0.8 to 2.3 apart. The noise streams are torch's own,
to 2.4e-7.

On 42 requests rendered end to end, the text front end equals the reference's calls: chunks, prompt
ids, phones, tokens, spans and pauses. The timing plan comes next. It rounds and thresholds its head's
outputs, so a pause appears or vanishes when a logit moves by a few thousandths, and the reference's
plan moves the same way when its Barbet runs in float32: on one 100-character text that changes 71
of 178 units and 86 ticks in all, the units and ticks the plugin differs by. Where the plan is equal,
the anchor waveform's cosine with the reference's is 0.96 to 0.9996. Audio lengths are within 0.1 s
of the reference's on 34 of the 42 requests and within 6 % on all of them. The speaker embedding's
cosine is 0.99 at the median, and the mel similarity 0.855 to 0.969, against 0.866 to 0.881 between
two seeds of the reference itself. The plugin's output is another reading in the same voice, not the
reference's samples.

## Not measured

- The host's own overhead, beyond the two timings above.
- The reference's speed on a GPU runtime: the parity runs used torch on the CPU, 58 to 429 s a
  case, which is no baseline.
- 8-bit or any other quantized pack; the plugin serves the pack as converted.
- Audio quality by listening, and by any quality model; the ASR above is intelligibility only.

## Not supported

- Reference audio, cloning and the reference's recording path: the fields above are refused by name.
- An anchored renderer (`"anchor": true` in `config.json`): refused at load, the layout is not ported.
- Streaming chunk delivery. The response is one WAV.
- `speed` other than 1.0, and any `response_format` but `wav`.
- `[台語]` text when the pack has no Tâi-lô rows, and a `[台語]` sentence its phrase table lacks.
- Latin letters when the pack carries no English part.
- `[text]{=...}`: parsed and it holds the span together, but it changes no reading.
