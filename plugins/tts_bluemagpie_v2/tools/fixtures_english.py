#!/usr/bin/env python3
"""The fixture of english.zig: the reference's English reader on a corpus of words, and the scratch bundle it reads.

    fixtures_english.py [bundle] [--out fixture]

Reference: OpenFormosa/BlueMagpie-TTS-v2 at 458703a485 — `renderer-v6/english.py:15-83` (the unstressed lexicon),
`renderer-v6/english_stress.py:17-97` (the same cascade with the primary-stress digit) and
`renderer-v6/english_g2p.py:52-140` (the out-of-vocabulary reader: `extra.dict`, the n-best tables, the compound
referee `en_common.json`, `split_at`).  The interpreter's own case rules (`str.isupper`, `str.lower`) are what the
reference applies to a word; the module mirrors them.

The bundle is gated and is never downloaded.  The script builds a scratch one at `<bundle>` holding only what this
code path reads: the public CMUdict at `third_party/cmudict.dict`, and the tables the bundle alone carries
(`tables/extra.dict`, `tables/g2p_words.json`, `tables/g2p_words_compound.json`, `tables/g2p_lexicon.json`,
`tables/en_common.json`) written here in exactly the schema `english_g2p.py` reads.  Copies of the three modules sit
in `<bundle>/run/` with `models/` and `data/` linked as `scripts/install_assets.py` links them, because each module
resolves its tables from its own directory (`english.py:24`, `english_g2p.py:29`).

The reader is the reference's own `Reader` (no model: `table=True, voted=True, model=False`) with a stub letter-to-
phone model behind it, so a word the n-best tables do not carry is read from the recorded `nbest` input — the same
list `heads.zig`'s G2P hands the module at run time.  Every expected value below is the reference's output.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

REFERENCE = Path.home() / 'tmp/bluemagpie-v2/repo'
REVISION = '458703a485'
CMUDICT_URL = 'https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict'
CMUDICT = Path('/tmp/bm/v2/english/cmudict.dict')

# ── the tables the bundle alone carries, in the schema english_g2p.py reads ────────────────────────────────────────
# extra.dict: `word phones...`, `#` starts a comment, a line with one field is skipped (`english_g2p.py:54-58`).
EXTRA = """\
elon IY1 L AA N
uniqlo Y UW1 N IY K L OW1              # brand, hand lexicon
openai OW1 P AH N EY2 AY1
nvidia EH N V IH1 D IY AH
# one field only: the reader skips it
singleword
"""

# g2p_words.json / g2p_words_compound.json: {word: [[phones], ...]} best first (`english_g2p.py:59-61,69-71`).
# These stand in for the model's n-best on the training corpus; the compound table is keyed by the same `key()`.
G2P_WORDS = {
    'tiktok': [['T', 'IH1', 'K', 'T', 'AA1', 'K'], ['T', 'IH1', 'K', 'T', 'AH', 'K'],
               ['T', 'IH1', 'K', 'T', 'OW1', 'K'], ['T', 'AY1', 'K', 'T', 'AA1', 'K'],
               ['T', 'IH1', 'K', 'T', 'IH1', 'K']],
    'zzyzx': [['Z', 'AY1', 'Z', 'IH', 'K', 'S'], ['Z', 'IY1', 'Z', 'IY', 'EH', 'K', 'S']],
    'kamala': [['K', 'AA1', 'M', 'AH', 'L', 'AH']],
    'qwx': [['K', 'W', 'IH', 'K', 'S']],
}
G2P_COMPOUND = {
    'substack': [['S', 'AH1', 'B', 'S', 'T', 'AE1', 'K']],
    'pretrain': [['P', 'R', 'IY1', 'T', 'R', 'EY1', 'N']],
    'youtuber': [['Y', 'UW1', 'T', 'UW1', 'B', 'ER']],
    'hiphop': [['HH', 'IH1', 'P', 'HH', 'AA1', 'P']],
    'coinbase': [['K', 'OY1', 'N', 'B', 'EY1', 'S']],
    'backpropagation': [['B', 'AE1', 'K', 'P', 'R', 'AA2', 'P', 'AH', 'G', 'EY1', 'SH', 'AH', 'N']],
}
# g2p_lexicon.json: {word: [phones]} — the alternative the aligner voted for (`english_g2p.py:62,94-100`).
VOTED = {
    'zzyzx': ['Z', 'IY1', 'Z', 'IY', 'EH', 'K', 'S'],
    'hiphop': ['HH', 'IH1', 'P', 'HH', 'AA1', 'P'],
    'substack': ['S', 'AH1', 'B', 'S', 'T', 'AE1', 'K'],
}
# en_common.json: {word: occurrences}; the referee prefers two common words (`english_g2p.py:83-92`).
COMMON = {
    'sub': 50, 'stack': 400, 'subs': 2, 'tack': 2,
    'pret': 0, 'rain': 40, 'pre': 0, 'train': 500,
    'back': 500, 'propagation': 25, 'hip': 80, 'hop': 60,
    'coin': 50, 'base': 600, 'you': 900, 'tuber': 12, 'tube': 700,
    'face': 300, 'book': 400, 'rna': 30, 'kam': 2, 'ala': 3,
}
# The letter-to-phone model's n-best for a word no table carries: the input the module is handed at run time.
MODEL_NBEST = {
    'zzyzx': [['Z', 'AY1', 'Z', 'IH', 'K', 'S'], ['Z', 'IY1', 'Z', 'IY', 'EH', 'K', 'S']],
    'qwx': [['K', 'W', 'IH', 'K', 'S']],
    'kamala': [['K', 'AA1', 'M', 'AH', 'L', 'AH'], ['K', 'AH', 'M', 'AA1', 'L', 'AH']],
    'qatar': [['K', 'AH', 'T', 'AA1', 'R'], ['K', 'AA1', 'T', 'AA', 'R']],
    'k8s': [['K', 'EY1', 'T', 'IY', 'Z'], ['K', 'EY1', 'T', 'IY', 'EH', 'S']],
    # five alternatives: the reader takes the first four (`english_g2p.py:69-71`), the aligner up to five places.
    'covid': [['K', 'OW1', 'V', 'IH', 'D'], ['K', 'OW1', 'V', 'IY', 'D'], ['K', 'AA1', 'V', 'IH', 'D'],
              ['K', 'OW1', 'F', 'IH', 'D'], ['K', 'OW1', 'V', 'IH', 'T']],
    'printf': [['P', 'R', 'IH1', 'N', 'T', 'F'], ['P', 'R', 'IH1', 'N', 'F']],
    'mp': [['EH', 'M', 'P', 'IY1', 'TH', 'R', 'IY'], ['EH', 'M', 'P', 'IY1']],
    'pcie': [['P', 'IY1', 'S', 'IY', 'AY', 'IY'], ['P', 'IY1', 'S', 'IY1']],
    'zzz': [['Z', 'IY1', 'Z', 'IY', 'Z', 'IY']],
    'tw': [['T', 'W', 'IH', 'K', 'S'], ['T', 'W', 'IH', 'S', 'T']],
    'ml': [['EH', 'M', 'AH', 'L']],
}

# ── the corpus ────────────────────────────────────────────────────────────────────────────────────────────────────
# `english_g2p.py:116-135` decides the order the engine re-reads a word for; this corpus reaches every branch:
# dict, suffix (each ending), camel, compound, letters, extra, split, g2p, voted, unknown — and the edge cases the
# ticket names: variants, comment lines, hyphenated words, apostrophes, digits, Unicode, fullwidth, non-BMP.
WORDS = """
a the either route tomato data economics schedule often comfortable interesting read lead wind live record
present object permit export import conduct contest address license close house use excuse abuse bow tear row
sow does was been again missouri garage caribbean almond pecan adult envelope pajamas apricot aalborg aalto
hello world computer language speech synthesis model neural network transformer attention phone sound voice time
people year way day man thing woman life child school state family student group country problem hand part place
case week company system program question work government number night point home water room mother area money
story fact month right study book eye job word business issue side kind head service friend father power hour
game line end member law car city community name president team minute idea kid body information back parent face
others level office door health person art war history party result change morning reason research girl guy
moment air teacher force education

googling googled googlers googler googles google google's NASA's podcasters podcast's podcasts faxs
websiteed podcasted kayaked zebraed penguined bloged websiteing bloging zebraing websiteer blogers podcastly
blogly zebraly kappaes podcastes

ChatGPT iPhone iPad eBay YouTube GitHub Facebook LinkedIn PowerPoint JavaScript McDonald McDonald's BlackBerry
WordPress PayPal WhatsApp MasterCard OpenAI DeepMind BlueMagpie substack Substack SUBSTACK coinbase Coinbase
hiphop pretrain retrain backpropagation downloader uploader youtuber YouTuber McSpeech

Hello HELLO TikTok TIKTOK ZZYZX GPT BMW IBM API CPU GPU RAM SQL HTML CSS JSON XML PDF NFT USA UK LA NYC ml tw pcie qwx zzz hmm shh pfft mm
tv bc qatar printf ẞ ẞA Ⅰ Ǆ ǅ abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz

state-of-the-art part-time well-being e-mail up-to-date twenty-one mother-in-law x-ray
don't o'clock it's I'm you're we've they'll 'tis 'bout 'em rock'n'roll quoted dogs' 'quoted'
B2B 3D 3D2 A1 2FA mp3 4K covid19 42 1st 2nd 3rd
café naïve ＡＢＣ ÉCOLE Über İstanbul Ångström Ω Привет 日本語 ａｂｃ ΑΒΓ Ünïcödé
""".split()

# Words whose reading the ticket names but the corpus above does not: they carry a hyphen, digits or an apostrophe.
EXTRA_WORDS = ['tiktok', 'elon', 'uniqlo', 'zzyzx', 'qatar', 'k8s', 'kamala', 'unstake', '9/11', 'COVID-19',
               'café\'s', 'x', 'X', 'a.', 'hello.', "'", "''"]

UNICODE_WORDS = ['café', 'naïve', 'ＡＢＣ', 'ÉCOLE', 'Über', 'İstanbul', 'e\u0301', '\U0001F600',
                 '\U00020000', '\U0001D54F', '\u00df', '\u0130', '\u212a', 'ẞ', 'Ⅰ', 'Ǆ', 'ǅ']
# The uppercase form of each holds ASCII letters (`english.py:33` over the word as given): the ligatures and the
# letters that uppercase into an ASCII one.
UPPER_WORDS = ['ﬁle', 'ﬀ', 'ﬂ', 'ﬃ', 'ﬄ', 'ﬅ', 'ﬆ', 'ŉ', 'ǰ', 'ẚ', 'ı', 'ſ']
WORDS = list(dict.fromkeys(WORDS + EXTRA_WORDS + UNICODE_WORDS + UPPER_WORDS))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_bundle(bundle):
    """The scratch bundle: public assets copied, gated tables written in the schema the reference reads."""
    run = bundle / 'run'
    (bundle / 'third_party').mkdir(parents=True, exist_ok=True)
    (bundle / 'tables').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CMUDICT, bundle / 'third_party/cmudict.dict')
    (bundle / 'tables/extra.dict').write_text(EXTRA)
    (bundle / 'tables/g2p_words.json').write_text(json.dumps(G2P_WORDS))
    (bundle / 'tables/g2p_words_compound.json').write_text(json.dumps(G2P_COMPOUND))
    (bundle / 'tables/g2p_lexicon.json').write_text(json.dumps(VOTED))
    (bundle / 'tables/en_common.json').write_text(json.dumps(COMMON))
    if run.exists():
        shutil.rmtree(run)
    (run / 'models').mkdir(parents=True)
    (run / 'data').mkdir(parents=True)
    for name in ('english.py', 'english_stress.py', 'english_g2p.py'):
        shutil.copyfile(REFERENCE / 'renderer-v6' / name, run / name)
    # install_assets.py:7 links these two; the other bundle tables are for other modules.
    (run / 'models/cmudict.dict').symlink_to(bundle / 'third_party/cmudict.dict')
    (run / 'models/extra.dict').symlink_to(bundle / 'tables/extra.dict')
    (run / 'models/en_common.json').symlink_to(bundle / 'tables/en_common.json')
    (run / 'models/g2p_lexicon.json').symlink_to(bundle / 'tables/g2p_lexicon.json')
    (run / 'data/g2p_words.json').symlink_to(bundle / 'tables/g2p_words.json')
    (run / 'data/g2p_words_compound.json').symlink_to(bundle / 'tables/g2p_words_compound.json')
    return run


def load(run):
    sys.path.insert(0, str(run))
    import english
    import english_g2p
    import english_stress
    return english, english_stress, english_g2p


class Stub:
    """The letter-to-phone model, stood in by the recorded n-best (`english_g2p.py:69-71`), noting every key it is asked for."""

    def __init__(self, table):
        self.table = table
        self.keys = []

    def nbest(self, w, k=4):
        self.keys.append(w)
        return [(list(p), 0.0) for p in self.table.get(w, [])][:k]


def cases(english, stress, g2p, model_nbest=MODEL_NBEST, corpus_words=WORDS):
    lex, lex1 = english.Lexicon(), stress.StressLexicon()
    reader = g2p.Reader(table=True, voted=True, model=False)
    reader.g2p = Stub(model_nbest)
    out = []
    for word in corpus_words:
        ph, how = lex.phones(word)
        a, ahow = reader.alts(word)
        asked = list(reader.g2p.keys)                     # where the reference ran the model for `alts`
        reader.g2p.keys.clear()
        split_at = reader.split_at(word)
        out.append(dict(word=word, phones=ph, how=how,
                        # what the engine (`engine.py:708`) and the code-switch front end (`frontend_cs.py:33`) read of the word
                        stressed=lex1.read(word, spell_unknown=True), spelled=lex.spell(word),
                        alts=a if a is not None else None, alts_how=ahow,
                        nbest=model_nbest.get(g2p.key(word), []),
                        asked=asked, split_at=split_at, split_asked=list(reader.g2p.keys)))
    return out


def cmp_words(path):
    """Every `word` a CMUdict-shaped file yields (`english.py:25-30` / `english_g2p.py:54-58`)."""
    out = []
    for line in path.read_text(encoding='utf-8').splitlines():
        f = line.split('#')[0].split()
        if len(f) > 1:
            out.append(f[0])
    return out


def stride(seq, n):
    """A deterministic sample of at most about `n` entries, first to last."""
    step = max(1, len(seq) // n)
    return list(seq)[::step]


def real_corpus(bundle, g2p):
    """The corpus the real tables themselves decide, plus the scratch corpus's edge cases.

    Every word of `extra.dict`, every word of `g2p_lexicon.json`, every spelling that collapses into another one
    under `key()` (the reader keeps the file's last, `english_g2p.py:59`), every table spelling `key()` rewrites,
    a stride sample of the n-best table, every CMUdict word carrying punctuation and a stride sample of the rest.
    """
    words = list(WORDS)
    tables = {}
    for name in ('g2p_words.json', 'g2p_words_compound.json', 'g2p_lexicon.json', 'en_common.json'):
        tables[name] = json.loads((bundle / 'tables' / name).read_text(encoding='utf-8'))
    extra = cmp_words(bundle / 'tables/extra.dict')
    words += extra
    words += list(tables['g2p_lexicon.json'])
    by_key = {}
    for name in ('g2p_words.json', 'g2p_words_compound.json'):
        for w in tables[name]:
            by_key.setdefault(g2p.key(w), []).append(w)
    collisions = [w for v in by_key.values() if len(v) > 1 for w in v]
    rewritten = [w for name in ('g2p_words.json', 'g2p_words_compound.json') for w in tables[name]
                 if g2p.key(w) != w.lower() or any(c not in "abcdefghijklmnopqrstuvwxyz'" for c in w.lower())]
    words += collisions + rewritten
    rest = sorted(set(tables['g2p_words.json']) | set(tables['g2p_words_compound.json']))
    words += stride(rest, 4000)
    cmu = cmp_words(bundle / 'third_party/cmudict.dict')
    punct = [w for w in cmu if not re.fullmatch(r"[A-Za-z']+", w)]
    words += punct
    words += stride(sorted(set(cmu)), 3000)
    note = {'extra.dict': len(extra), 'voted': len(tables['g2p_lexicon.json']),
            'key_collisions': len(collisions) // 2 if collisions else 0,
            'collided_spellings': len(collisions), 'key_rewritten': len(rewritten),
            'nbest_sampled': len(stride(rest, 4000)), 'cmudict': len(cmu),
            'cmudict_punctuation': len(punct), 'cmudict_sampled': len(stride(sorted(set(cmu)), 3000))}
    return list(dict.fromkeys(words)), note


REAL_LINKS = {'models/cmudict.dict': 'third_party/cmudict.dict',
              'models/extra.dict': 'tables/extra.dict',
              'models/en_common.json': 'tables/en_common.json',
              'models/g2p_lexicon.json': 'tables/g2p_lexicon.json',
              'data/g2p_words.json': 'tables/g2p_words.json',
              'data/g2p_words_compound.json': 'tables/g2p_words_compound.json'}


def real_run(bundle, out):
    """The reference modules reading the real bundle: copies of the modules beside links to the bundle's files."""
    run = out / 'ref'
    if run.exists():
        shutil.rmtree(run)
    (run / 'models').mkdir(parents=True)
    (run / 'data').mkdir(parents=True)
    for name in ('english.py', 'english_stress.py', 'english_g2p.py'):
        shutil.copyfile(REFERENCE / 'renderer-v6' / name, run / name)
    for rel, target in REAL_LINKS.items():
        (run / rel).symlink_to((bundle / target).resolve())
    return run


def check_pack(pack, bundle):
    """The pack was built from this bundle: its sidecar's source and output hashes hold."""
    prov = json.loads((pack / 'PROVENANCE.json').read_text(encoding='utf-8'))
    if prov['reference']['revision'] != '7b54570fb8b4b06a77b065fb71a3a970d1f6a8a0':
        raise SystemExit(f"{pack}: sidecar revision {prov['reference']['revision']} is not the bundle's")
    for rel, info in prov['sources'].items():
        got = sha256(bundle / rel)
        if got != info['sha256']:
            raise SystemExit(f'{pack}: source {rel} is {got}, the sidecar records {info["sha256"]}')
    for name, info in prov['outputs'].items():
        got = sha256(pack / name)
        if got != info['sha256']:
            raise SystemExit(f'{pack}: {name} is {got}, the sidecar records {info["sha256"]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bundle', nargs='?', default=None)
    ap.add_argument('--bundle', dest='real_bundle', type=Path, default=None, help='the real bundle: generate from it')
    ap.add_argument('--pack', type=Path, default=None, help="the pack's english/ directory, checked against the bundle")
    ap.add_argument('--out', default='/tmp/bm/v2/fx/english/english.json')
    a = ap.parse_args()
    rev = os.popen(f'git -C {REFERENCE} rev-parse HEAD').read().strip()
    if not rev.startswith(REVISION):
        raise SystemExit(f'{REFERENCE} is at {rev}, not {REVISION}')
    if a.real_bundle is not None:
        bundle = a.real_bundle.resolve()
        if a.pack is None:
            raise SystemExit('--bundle needs --pack')
        check_pack(a.pack.resolve(), bundle)
        out_dir = Path(a.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / 'english.json'
        run = real_run(bundle, out_dir)
        english, stress, g2p = load(run)
        words, note = real_corpus(bundle, g2p)
        fixture = dict(
            revision=REVISION,
            real=True,
            assets=dict(
                bundle=str(bundle), sources={rel: sha256(bundle / rel) for rel in REAL_LINKS.values()},
                note=note,
            ),
            cases=cases(english, stress, g2p, model_nbest={}, corpus_words=words),
        )
    else:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        bundle = Path(a.bundle or '/tmp/bm/v2/fe-bundle-english')
        run = write_bundle(bundle)
        english, stress, g2p = load(run)
        fixture = dict(
            revision=REVISION,
            assets=dict(
                cmudict=dict(url=CMUDICT_URL, bytes=CMUDICT.stat().st_size, sha256=sha256(CMUDICT),
                             entries=len(english.Lexicon().d)),
                tables={p.name: sha256(p) for p in sorted((bundle / 'tables').iterdir())},
            ),
            cases=cases(english, stress, g2p),
        )
    out.write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + '\n')
    hows, ahows = {}, {}
    for c in fixture['cases']:
        hows[c['how']] = hows.get(c['how'], 0) + 1
        ahows[c['alts_how']] = ahows.get(c['alts_how'], 0) + 1
    splits = [(c['word'], c['split_at']) for c in fixture['cases'] if c['split_at']]
    print(f'{len(fixture["cases"])} cases -> {out}')
    if fixture.get('real'):
        print('  corpus:', fixture['assets']['note'])
    print('  lexicon how:', dict(sorted(hows.items())))
    print('  reader  how:', dict(sorted(ahows.items())))
    print(f'  {len(splits)} splits at:', splits[:10], '…' if len(splits) > 10 else '')


if __name__ == '__main__':
    main()
