#!/usr/bin/env python3
"""The fixture of `taiwanese.zig`: the reference `nan/` modules at `458703a485`, run on a scratch bundle.

    fixtures_taiwanese.py [--out DIR] [--repo DIR] [--bundle DIR]

The real bundle is gated, so this script writes its own small bundle under `--bundle` (default
`/tmp/bm/v2/fe-bundle-taiwanese`) in exactly the schema the reference reads: `tables/han2tl.json`
({stretch: 'syllable syllable'}), `tables/tl_words.json` ({word: '110'}, one bit per character),
`tables/zh2tw.json` ({Mandarin: Taiwanese}) and `tables/kautian.ods`, an ODS this script writes with the 語音差異
sheet of the dictionary (that sheet is what `nan/accent_region.py build` reads; the expected place table below is
its own output on that file). The reference modules are copied from `--repo` and read those files; every
expected value below is their own output (`tl_phones.symbols_of`, `tl_front.TLFront.__call__`,
`engine.Engine.place_accent / place_readings / tl_links`, whose source is taken from `renderer-v5/engine.py`
and run with a stand-in object, because importing the engine needs torch, soundfile and soxr).

Two halves: (a) `phones` on every syllable the enumeration builds from the code's own lists -- initials,
vowels (oral and nasal), codas, tones 1-9 and a tone the symbol set does not have (0; none is "0" here: the reference's `tone_of`
keeps an empty tone, which builds a symbol no row has, so a bare base is not in the inventory), syllabic m/ng, every two- and three-vowel nucleus and
every two-coda final -- each joined and unjoined; (b) the front end on the text bank: written Taiwanese,
`{台:...}` spans with and without hyphens, word boundaries that block a reading, unknown characters,
Arabic and fullwidth digits, places in the description, and Mandarin.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import itertools
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

REV = '458703a485'

HAN2TL = {
    '逐': 'tak8', '家': 'ka1', '好': 'ho2', '今': 'kin1', '仔': 'a2', '日': 'jit8', '欲': 'beh4', '來': 'lai5',
    '講': 'kong2', '機': 'ki1', '器': 'khi3', '學': 'hak8', '習': 'sip8', '阮': 'guan2', '阿': 'a1', '母': 'bu2',
    '去': 'khi3', '菜': 'tshai3', '市': 'tshi7', '買': 'be2', '雞': 'ke1', '肉': 'bah4', '轉': 'tng2', '煮': 'tsu2',
    '飯': 'png7', '熱': 'juah8', '天': 'thinn1', '的': 'e5', '時': 'si5', '陣': 'tsun7', '伊': 'i1', '攏': 'long2',
    '會': 'e7', '溪': 'khe1', '邊': 'pinn1', '釣': 'tio3', '魚': 'hi5', '毋': 'm7', '通': 'thong1', '過': 'kue3',
    '喙': 'tshui3', '𪜶': 'in1', '大': 'tai7', '蹛': 'tua3', '佇': 'ti7', '臺': 'tai5', '北': 'pak4', '這': 'tse1',
    '个': 'e5', '物': 'mih8', '件': 'kiann7', '真': 'tsin1', '食': 'tsiah8', '我': 'gua2', '佮': 'kap4', '你': 'li2',
    '啥': 'siann2', '後': 'au7', '閣': 'koh4', '明': 'bing5', '人': 'lang5', '公': 'kong1', '園': 'hng5', '三': 'sann1',
    '店': 'tiam3', '滷': 'loo2', '傘': 'suann3', '出': 'tshut4', '門': 'mng5', '要': 'iau3', '記': 'ki3', '得': 'tit4',
    '帶': 'tua3', '雨': 'hoo7', '八': 'peh4', '街': 'ke1', '鞋': 'e5', '細': 'se3', '底': 'te2', '題': 'te5', '矮': 'e2',
    '初': 'tshe1', '批': 'phe1', '替': 'the3', '節': 'tseh4', '藝': 'ge7', '賣': 'be7', '濟': 'tse7', '媠': 'sui2',
    '囡': 'gin2', '跤': 'kha1', '暗': 'am3', '暝': 'me5', '啉': 'lim1', '呷': 'tsiah8', '睏': 'khun3', '徛': 'khia7',
    '倒': 'to2', '踅': 'seh8', '𣍐': 'be7', '𬦰': 'peh4', '敢': 'kann2', '著': 'tioh8', '才': 'tsiah4', '曉': 'hiau2',
    '煞': 'suah4', '竟': 'king2', '傷': 'siunn1', '誠': 'tsiann5', '足': 'tsiok4', '較': 'khah4', '上': 'siong7',
    '蓋': 'kai3', '爾': 'ni7', '按': 'an2', '呢': 'ne1', '彼': 'hit4', '咱': 'lan2', '恁': 'lin2', '遮': 'tsia1',
    '遐': 'hia1', '予': 'hoo7', '矣': 'ah4', '咧': 'leh4', '袂': 'be7', '甲': 'kah4', '咬': 'ka7', '項': 'hang7',
    '娘': 'niu5', '毛': 'moo1', '月': 'gueh8', '逐家': 'tak8 ke1', '今仔日': 'kin1 a2 jit8', '機器': 'ki1 khi3',
    '學習': 'hak8 sip8', '機器學習': 'ki1 khi3 hak8 sip8', '時陣': 'si5 tsun7', '雞肉': 'ke1 bah4', '菜市': 'tshai3 tshi7',
    '釣魚': 'tio3 hi5', '毋通': 'm7 thong1', '毋通過': 'm7 thong1 kue3', '大家': 'tak8 ke1', '物件': 'mih8 kiann7',
    '好食': 'ho2 tsiah8', '轉來': 'tng2 lai5', '煮飯': 'tsu2 png7', '阮阿母': 'guan2 a1 bu2', '公園': 'kong1 hng5',
    '出門': 'tshut4 mng5', '下雨': 'loh8 hoo7', '雨傘': 'hoo7 suann3', '逐家好': 'tak8 ke1 ho2', '後日': 'au7 jit8',
    '啥物': 'siann2 mih4', '物件好': 'mih8 kiann7 ho2', '真好': 'tsin1 ho2', '後日閣': 'au7 jit8 koh4', '阿明': 'a1 bing5',
    '菜市仔': 'tshai3 tshi7 a2', '說明': 'suat4 bing5', '明天': 'bin5 a2 tsai3', '說': 'kong2', '隻': 'tsiah4',
    '街仔': 'ke1 a2', '細漢': 'se3 han3', '買賣': 'be2 be7', '會曉': 'e7 hiau2',
}
TL_WORDS = {'逐家': '11', '市仔': '11', '菜市仔': '110', '雞肉': '10', '機器': '10', '學習': '10', '時陣': '10',
            '釣魚': '10', '今仔日': '110', '物件': '10', '阮阿母': '111', '食飯': '10', '逐家好': '110',
            '機器學習': '1110', '公園': '10', '出門': '10', '雨傘': '10', '毋通': '11', '大家': '10', '轉來': '10'}
PLACES = ['鹿港', '三峽', '臺北', '宜蘭', '臺南', '高雄', '金門', '馬公', '新竹', '臺中']


def cell(text=None, repeat=1, value=None, formula=None):
    """One `table:table-cell`: display text (what the reference reads), an optional repeat, a numeric value or a formula."""
    attrs = ''
    if repeat != 1:
        attrs += f' table:number-columns-repeated="{repeat}"'
    if formula is not None:
        attrs += f' table:formula="of:={escape(formula, {chr(34): "&quot;"})}"'
    if value is not None:
        attrs += f' office:value-type="float" office:value="{value}"'
    elif text is not None:
        attrs += ' office:value-type="string"'
    if text is None:
        return f'<table:table-cell{attrs}/>'
    return f'<table:table-cell{attrs}><text:p>{escape(text)}</text:p></table:table-cell>'


def row(*cells):
    return '<table:table-row>' + ''.join(cells) + '</table:table-row>'


def content_xml(sheets):
    body = ''.join(f'<table:table table:name="{escape(name)}">' + ''.join(rows) + '</table:table>'
                   for name, rows in sheets)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
            'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
            'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" office:version="1.3">'
            '<office:body><office:spreadsheet>' + body + '</office:spreadsheet></office:body>'
            '</office:document-content>').encode('utf-8')


def zip_of(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr(zipfile.ZipInfo('mimetype'), 'application/vnd.oasis.opendocument.spreadsheet',
                   compress_type=zipfile.ZIP_STORED)
        for name, data in files.items():
            z.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def ods(sheets):
    return zip_of({'content.xml': content_xml(sheets)})


# The 語音差異 rows of the scratch dictionary: the layout `accent_region.build` reads, with the cell forms that
# make its rules visible -- a comma and a slash after the reading, spaces around it, a formula cell and a numeric
# cell whose display text is the reading, repeated empty cells, an unreadable cell, a row shorter than 12 cells,
# a row with no character, and rows whose readings do not differ by place.
GOOD_ROWS = [
    row(cell('編號'), cell('字'), *[cell(p + '腔') for p in PLACES]),
    row(cell('八'), cell('八'), cell('pueh4, pueh8'), cell('pueh4/pueh8'), cell(' pueh4 '),
        cell('peh4', formula='"peh4"'), cell('peh4'), cell('peh4'), cell('xyz'), cell(),
        cell('pueh4'), cell('peh4')),
    row(cell('雞'), cell('雞'), cell('kue1'), cell(repeat=2), cell('ke1'), cell('ke1'), cell('ke1'),
        cell('kue1', value='1'), cell('kue1', formula='"kue1"'), cell('kue1', repeat=2)),
    row(cell('八'), cell('八'), cell('pueh4'), cell('pueh4'), cell('pueh4')),  # five cells: skipped
    row(cell('八'), cell(), *[cell('pueh4')] * 10),  # no character: skipped
    row(cell('八'), cell('八'), *[cell('pueh4')] * 10),  # one reading only: dropped
    row(cell('雞'), cell('雞'), *[cell('ke1')] * 10),  # one reading only: dropped
    row(cell('雞'), cell('雞'), *[cell('xyz')] * 10),  # no reading at all: dropped
]


def good_ods():
    return ods([('其他的表', [row(cell('字'), cell('八'), cell('pueh4'))]), ('語音差異', GOOD_ROWS)])


def bad_ods(good, xml):
    """Files the plugin must refuse by name; expected outputs are the plugin's own errors, not the reference's."""
    cut = xml.index(b'</table:table-row>') + 8
    short_header = [row(cell('編號'), cell('字'), cell('鹿港'), cell('三峽'), cell('臺北'))] + GOOD_ROWS[1:]
    return {
        'no_content': zip_of({}),
        'truncated_zip': good[:int(len(good) * 0.6)],
        'truncated_xml': zip_of({'content.xml': xml[:cut]}),
        'short_header': ods([('語音差異', short_header)]),
        'missing_sheet': ods([('其他的表', GOOD_ROWS)]),
        'absurd_repeat': ods([('語音差異', [GOOD_ROWS[0], row(cell('八'), cell('八'), cell('pueh4', repeat=100000000))])]),
    }


ZH2TW = {'下雨了。': '落雨矣。', '出門要記得帶雨傘。': '出門愛會記得紮雨傘。'}


def byte_off(text, cp):
    return len(text[:cp].encode('utf-8'))


def wd(text, *chunks):
    out, pos = [], 0
    for c in chunks:
        assert text.startswith(c, pos), (text, c, pos)
        out.append((pos, pos + len(c)))
        pos += len(c)
    assert pos == len(text), (text, pos)
    return out


def write_bundle(bundle):
    tables = bundle / 'tables'
    models = bundle / 'nan/models'
    tables.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    for path, value in ((tables / 'han2tl.json', HAN2TL), (tables / 'tl_words.json', TL_WORDS),
                        (tables / 'zh2tw.json', ZH2TW)):
        path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True), encoding='utf-8')
    (tables / 'kautian.ods').write_bytes(good_ods())


def reference(repo, bundle, out):
    """The reference modules, copied beside copies of the tables (nan/models, nan/data as install_assets links them)."""
    run = out / 'ref' / 'nan'
    run.mkdir(parents=True, exist_ok=True)
    for name in ('tl_phones.py', 'tl_front.py', 'tl_words.py', 'tailo_text.py', 'accent.py', 'accent_region.py'):
        shutil.copyfile(repo / 'nan' / name, run / name)
    (run / 'models').mkdir(exist_ok=True)
    (run / 'data').mkdir(exist_ok=True)
    for name in ('han2tl.json', 'tl_words.json'):
        (run / 'models' / name).write_text((bundle / 'tables' / name).read_text(encoding='utf-8'), encoding='utf-8')
    (run / 'data' / 'zh2tw.json').write_text((bundle / 'tables/zh2tw.json').read_text(encoding='utf-8'), encoding='utf-8')
    for rel in ('tables/tailo_syllables.json', 'tables/tl_logdur.json'):
        if (bundle / rel).exists():
            target = run / ('models' if rel.endswith('tailo_syllables.json') else 'data') / Path(rel).name
            target.write_text((bundle / rel).read_text(encoding='utf-8'), encoding='utf-8')
    sys.path.insert(0, str(run))
    import tl_front
    import tl_phones
    import tl_words

    src = (repo / 'renderer-v5/engine.py').read_text(encoding='utf-8')
    cls = [n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == 'Engine'][0]
    want = {'tl_links', 'place_readings', 'place_accent'}
    ns = {'sys': sys, 're': re, 'HERE': repo / 'renderer-v5', 'NAN_TAG': '[台語]',
          'TL_HAN': re.compile(r'[㐀-鿿\U00020000-\U0003ffff]'), 'SPOKEN': re.compile(r'[一-鿿]')}
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in want]
    exec(compile(ast.Module(body=body, type_ignores=[]), 'renderer-v5/engine.py', 'exec'), ns)
    sys.path.insert(0, str(repo / 'renderer-v5'))
    try:
        import control
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f'cannot import renderer-v5/control.py (needs numpy and prosody): {exc!r}')
    return tl_front, tl_phones, tl_words, ns, control


class Fake:
    def __init__(self, front, linker):
        self.tlf = front
        self.tl_link = linker
        self.tl_place = None


def build_phones(tl_phones):
    rows = {**tl_phones.ROW, **tl_phones.ROW_S}
    ini = [''] + list(tl_phones.INITIALS)
    vow = list(tl_phones.VOWELS)
    cod = list(tl_phones.CODAS)
    tones = ['0'] + list('123456789')
    bases = []
    for i, v, n, c, t in itertools.product(ini, vow, ('', 'nn'), [''] + cod, tones):
        bases.append(i + v + n + c + t)
    for s in ('m', 'ng'):
        for t in tones:
            bases.append(s + t)
    for k in (2, 3):
        for vs in itertools.product(vow, repeat=k):
            for n in ('', 'nn'):
                for t in ('0', '1', '4'):
                    for i in ('', 'tsh'):
                        bases.append(i + ''.join(vs) + n + t)
    for v in vow:
        for n in ('', 'nn'):
            for c1, c2 in itertools.product(cod, cod):
                for i in ('', 'kh'):
                    bases.append(i + v + n + c1 + c2 + '1')
    bases = [b for b in dict.fromkeys(bases) if tl_phones.symbols_of(b, False) is not None]
    cases = []
    for b in bases:
        for joined in (False, True):
            syl = tl_phones.symbols_of(b, joined)
            if syl is None:  # a combination `_parts` refuses (a nasal + ng/n, a vowel after a coda)
                continue
            cases.append([b, 1 if joined else 0, ' '.join(syl), ' '.join(rows[s] for s in syl)])
    return bases, cases


def build_texts(tl_front, tl_phones, tl_words, ns, control):
    rows = {**tl_phones.ROW, **tl_phones.ROW_S}
    cases = []

    def case(raw, words=None, description=None):
        parsed = control.parse(raw, latin=True)
        text = parsed.text
        cp_spans = [(s['a'], s['b'], s['tl']) for s in parsed.spans if s.get('tl')]
        front = tl_front.TLFront()
        fake = Fake(front, tl_words.Linker())
        place, description_out = ns['place_accent'](fake, description)
        fake.tl_place = place
        groups, unknown = front(text, cp_spans, words)
        if place:
            groups = ns['place_readings'](fake, text, groups, [(a, b) for a, b, _ in cp_spans])
        rec = {
            'text': text,
            'spans': [[byte_off(text, a), byte_off(text, b), tl] for a, b, tl in cp_spans],
            'words': [[byte_off(text, a), byte_off(text, b)] for a, b in (words or ())],
            'description': description,
            'groups': [[byte_off(text, a), byte_off(text, b), syl] for a, b, syl in groups],
            'unknown': list(unknown),
            'place': place,
            'description_out': description_out,
        }
        if not groups:
            rec['error'] = 'no_reading'
            cases.append(rec)
            return
        links = ns['tl_links'](fake, text, groups, cp_spans)
        rec['links'] = links
        rec['rows'] = [[[rows[s] for s in tl_phones.symbols_of(x, l)] for x, l in zip(syl, lk)]
                       for (a, b, syl), lk in zip(groups, links)]
        cases.append(rec)

    base = [
        '逐家好，今仔日欲來講機器學習。',
        '阮阿母逐日去菜市仔買雞肉，轉來煮飯。',
        '熱天的時陣，伊攏會去溪仔邊釣魚。',
        '毋通過喙',
        '𪜶大家攏蹛佇臺北。',
        '這个物件真好食。',
        '我佮你講。',
        '啥物人？',
        '後日閣來。',
        '阿明3人去公園。',
        '第二3个物件',
        '12345',
        '龘靐',
        '𠀀𪚥',
        '好食𠀀真好',
        '這家店的滷肉飯真好食。',
        'ＡＢＣ１２３這个物件真好食',
        '下雨了，出門要記得帶雨傘。',
        '說明天',
        '逐家',
        '阿母',
        '𪜶的物件',
    ]
    for t in base:
        case(t)
    case('說明天', words=wd('說明天', '說', '明天'))
    case('阮阿母逐日', words=wd('阮阿母逐日', '阮', '阿母', '逐日'))
    case('我佮你講', words=wd('我佮你講', '我', '佮', '你講'))
    case('好食真好', words=wd('好食真好', '好', '食真好'))
    case('毋通過喙', words=wd('毋通過喙', '毋', '通過喙'))

    marked = [
        '這家店的滷肉飯真的[好食]{台:hó-tsia̍h}。',
        '這家店的滷肉飯真的[好食]{台:ho2-tsiah8}。',
        '這家店的滷肉飯真的[好食]{台:ho2 tsiah8}。',
        '[阮阿母]{台:guan2-a1-bu2}逐日來。',
        '[逐家]{台:tak8-ke1-ho2}',
        '[逐家]{台:tak8 ke1}好',
        '[𪜶]{台:in1}大家',
        '[好，食]{台:ho2-tsiah8}',
        '[好食]{台:HÓ-TSIA̍H}真好',
        '[喙]{台:tshuì}',
        '[娘]{台:niû}',
        '[毛]{台:mo͘}',
        '[月]{台:gue̍h}',
        '[毛]{台:moⁿ}',
        '[逐家好]{台:tak8-ke1}',
        '[便當]{台:piān-tong}真好食',
        '下雨了，出門[好食]{台:ho2-tsiah8}。',
    ]
    for t in marked:
        case(t)
    case('伊買[雞]{台:kue1}肉', description='臺北腔')
    case('伊買[雞肉]{台:kue1-bah4}，後日閣來。', description='用宜蘭口音')
    case('伊買[雞肉]{台:ke1-bah4}，後日閣來。', description='臺北腔')

    accent_texts = [
        '伊買雞肉',
        '伊買八隻雞',
        '後日閣來',
        '我佇臺北街仔買鞋',
        '細漢的時陣逐家攏蹛佇遮',
        '買賣濟細底雞八會鞋街洗',
        '日熱人',
    ]
    descriptions = ['臺北腔', '用宜蘭口音', '宜蘭，語氣溫和', '南部', '來自新竹的工程師', '台北腔', '通行腔',
                    '腔調：臺北', '臺北腔，語氣溫和', '鹿港腔，語氣溫和', '', '語氣溫和']
    for t in accent_texts:
        for d in descriptions:
            case(t, description=d)
    for t in accent_texts:
        for p in ('鹿港', '三峽', '臺北', '宜蘭', '臺南', '高雄', '金門', '馬公', '新竹', '臺中'):
            case(t, description=p + '腔')
    return cases


def build_translations():
    return [
        {'text': '下雨了。', 'out': '落雨矣。'},
        {'text': '下雨了。出門要記得帶雨傘。', 'out': '落雨矣。出門愛會記得紮雨傘。'},
        {'text': '出門要記得帶雨傘。', 'out': '出門愛會記得紮雨傘。'},
        {'text': '天氣真好。', 'miss': True},
        {'text': '下雨了。天氣真好。', 'miss': True},
        {'text': '[好食]{台:hó-tsia̍h}', 'out': '[好食]{台:hó-tsia̍h}'},
        {'text': '毋通。', 'out': '毋通。'},
    ]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample(seq, n):
    """A deterministic at-most-`n` sample, first to last."""
    seq = list(seq)
    if len(seq) <= n:
        return seq
    step = max(1, len(seq) // n)
    out = seq[::step]
    return out[:n]


def real_tables(bundle):
    tables = {}
    for name in ('han2tl.json', 'tl_words.json', 'zh2tw.json', 'tailo_syllables.json', 'tl_logdur.json'):
        tables[name] = json.loads((bundle / 'tables' / name).read_text(encoding='utf-8'))
    return tables


def build_real_texts(tl_front, tl_phones, tl_words, ns, control, tables, regions, places):
    """Texts the real tables decide: every stretch length of `han2tl.json` and `tl_words.json`, the characters the real
    ODS gives a place reading, unknown characters, digits and Latin runs, `{台:...}` spans built from real readings, and
    the real translation cache's Mandarin sentences."""
    han2tl, words = tables['han2tl.json'], tables['tl_words.json']
    rowmap = {**tl_phones.ROW, **tl_phones.ROW_S}
    cases = []

    def case(raw, word_spans=None, description=None):
        parsed = control.parse(raw, latin=True)
        text = parsed.text
        cp_spans = [(s['a'], s['b'], s['tl']) for s in parsed.spans if s.get('tl')]
        front = tl_front.TLFront()
        fake = Fake(front, tl_words.Linker())
        place, description_out = ns['place_accent'](fake, description)
        fake.tl_place = place
        groups, unknown = front(text, cp_spans, word_spans)
        if place:
            groups = ns['place_readings'](fake, text, groups, [(a, b) for a, b, _ in cp_spans])
        rec = {
            'text': text,
            'spans': [[byte_off(text, a), byte_off(text, b), tl] for a, b, tl in cp_spans],
            'words': [[byte_off(text, a), byte_off(text, b)] for a, b in (word_spans or ())],
            'description': description,
            'groups': [[byte_off(text, a), byte_off(text, b), syl] for a, b, syl in groups],
            'unknown': list(unknown),
            'place': place,
            'description_out': description_out,
        }
        if not groups:
            rec['error'] = 'no_reading'
            cases.append(rec)
            return
        links = ns['tl_links'](fake, text, groups, cp_spans)
        rec['links'] = links
        rec['rows'] = [[[rowmap[s] for s in tl_phones.symbols_of(x, l)]
                        for x, l in zip(syl, lk)] for (a, b, syl), lk in zip(groups, links)]
        cases.append(rec)

    lengths = sorted({len(k) for k in han2tl})
    for length in lengths:
        keys = [k for k in han2tl if len(k) == length]
        for k in sample(keys, 40):
            case(k)
        for k in sample(keys, 10):
            case(k + k)
    wlens = sorted({len(k) for k in words})
    for length in wlens:
        for k in sample([k for k in words if len(k) == length], 30):
            case(k)
            case('伊' + k + '。')
    # Every reading kind the table has: numbered, multi-syllable, tone 1..9; a marked span over the same stretches.
    for k in sample(sorted(han2tl), 60):
        reading = han2tl[k]
        if ' ' in reading:
            case('[' + k + ']{台:' + reading.replace(' ', '-') + '}')
            case('[' + k + ']{台:' + reading + '}')
    for k in sample(sorted(han2tl), 20):
        case('[' + k + ']{台:' + han2tl[k].replace(' ', '-') + '-a1}')
    # The real ODS's place readings, read and described.
    region_chars = sorted(regions)
    for place in places:
        for k in sample(region_chars, 8):
            case(k, description=place + '腔')
        case(''.join(sample(region_chars, 12)), description=place + '腔')
    # Characters no reading table has, digits and Latin runs beside real words.
    known_chars = {c for k in han2tl for c in k}
    unknown_chars = []
    cp = 0x4E00
    while len(unknown_chars) < 4 and cp < 0x9FFF:
        if chr(cp) not in known_chars:
            unknown_chars.append(chr(cp))
        cp += 1
    for u in unknown_chars:
        case(u)
        case(sample(sorted(han2tl), 1)[0] + u)
    case(''.join(unknown_chars))
    for k in sample(sorted(words), 20):
        case(k + '3', word_spans=None)
        case('ABC' + k)
    for entry in tables['zh2tw.json']:
        case(entry)
    # Tâi-lô input: the real syllable inventory, written and hyphen-joined.
    tailo = sorted(tables['tailo_syllables.json'])
    for k in sample(tailo, 20):
        case(k)
        case('-'.join(sample(tailo, 3)))
    return cases


def check_pack(pack, bundle):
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
    if sha256(pack / 'kautian.ods') != sha256(bundle / 'tables/kautian.ods'):
        raise SystemExit(f"{pack}: kautian.ods is not the bundle's file")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, default=Path('/tmp/bm/v2/fx/taiwanese'))
    ap.add_argument('--repo', type=Path, default=Path('~/tmp/bluemagpie-v2/repo').expanduser())
    ap.add_argument('--bundle', type=Path, default=None, help='the real bundle: generate from it')
    ap.add_argument('--pack', type=Path, default=None, help="the pack's taiwanese/ directory, checked against the bundle")
    a = ap.parse_args()
    real = a.bundle is not None
    if real and a.pack is None:
        raise SystemExit('--bundle needs --pack')
    bundle = a.bundle.resolve() if real else Path('/tmp/bm/v2/fe-bundle-taiwanese')
    a.out.mkdir(parents=True, exist_ok=True)
    if not real:
        write_bundle(bundle)
    else:
        check_pack(a.pack.resolve(), bundle)
    tl_front, tl_phones, tl_words, ns, control = reference(a.repo, bundle, a.out)
    run = a.out / 'ref' / 'nan'
    sys.path.insert(0, str(run))
    import accent_region  # the reference's builder, from the copy `reference` made
    accents_path = run / 'models' / 'accent_regions.json'
    n_chars, n_rows, n_bad = accent_region.build(bundle / 'tables/kautian.ods', accents_path)
    accents = json.loads(accents_path.read_text(encoding='utf-8'))
    good = (bundle / 'tables/kautian.ods').read_bytes()
    xml = zipfile.ZipFile(io.BytesIO(good)).read('content.xml')
    bases, phones_cases = build_phones(tl_phones)
    if real:
        tables = real_tables(bundle)
        texts = build_real_texts(tl_front, tl_phones, tl_words, ns, control, tables, accents, PLACES)
        translations = [{'text': k, 'out': v} for k, v in tables['zh2tw.json'].items()]
        # A miss is a Mandarin sentence the cache does not have, in whole or in its joined parts, and with none of the
        # characters a Taiwanese-only sentence keeps (`taiwanese.zig translate` passes those through).
        tw_only = set('毋袂佇咧矣閣攏啥遮遐佮欲予阮恁逐蹛个濟媠𪜶𣍐囡')
        for candidate in ('天氣真好。', '今天星期一。', '我喜歡吃蘋果。', '他昨天沒有來。', '明天會更好。', '這個問題很重要。'):
            parts = [candidate] + ([candidate] if candidate[-1] in '。！？!?' else [])
            if candidate in tables['zh2tw.json'] or any(p in tables['zh2tw.json'] for p in parts):
                continue
            if any(c in tw_only for c in candidate):
                continue
            translations.append({'text': candidate, 'miss': True})
        if not any(t.get('miss') for t in translations):
            raise SystemExit('the real cache leaves no miss for the fixture')
        sources = ('tables/han2tl.json', 'tables/tl_words.json', 'tables/zh2tw.json', 'tables/kautian.ods',
                   'tables/tailo_syllables.json', 'tables/tl_logdur.json')
        assets = {rel: sha256(bundle / rel) for rel in sources}
        assets_note = f'the real bundle at {bundle}'
        # The real syllable inventory, joined and unjoined, beside the code's own enumeration. The inventory's keys
        # carry no tone (`tailo_text.inventory()`), and the reference's `tone_of` returns '' for a missing tone (''
        # is a substring of TONES), a symbol its own ROW lacks; a text's syllable always has one (`tailo_text.py:26`),
        # so the citation tone 1 is written.
        for syl in sorted(tables['tailo_syllables.json']):
            for joined in (False, True):
                sym = tl_phones.symbols_of(syl + '1', joined)
                if sym is None:
                    continue
                phones_cases.append([syl + '1', 1 if joined else 0, ' '.join(sym), ' '.join(({**tl_phones.ROW, **tl_phones.ROW_S})[s] for s in sym)])
    else:
        texts = build_texts(tl_front, tl_phones, tl_words, ns, control)
        translations = build_translations()
        assets = {}
        for p in (bundle / 'tables/han2tl.json', bundle / 'tables/tl_words.json', bundle / 'tables/zh2tw.json',
                  bundle / 'tables/kautian.ods'):
            assets[str(p.relative_to(bundle))] = sha256(p)
        assets_note = 'the scratch bundle this script wrote'
    out = {
        'reference': f'OpenFormosa/BlueMagpie-TTS-v2 {REV}',
        'assets': assets,
        'assets_note': assets_note,
        'phones': phones_cases,
        'texts': texts,
        'translations': translations,
        'ods': {
            'sha256': hashlib.sha256(good).hexdigest(),
            'regions': accents,
            'bad': {name: base64.b64encode(body).decode('ascii') for name, body in bad_ods(good, xml).items()},
        },
    }
    path = a.out / 'taiwanese.json'
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    print(f'{path}: {len(bases)} syllables ({len(phones_cases)} phone cases), {len(texts)} texts, '
          f'{len(translations)} translations, {n_chars} characters by place ({n_rows} rows, {n_bad} unreadable '
          f'cells) from the {"real" if real else "scratch"} ODS, {path.stat().st_size} bytes')


if __name__ == '__main__':
    main()
