# -*- coding: utf-8 -*-
"""API-driven translator for the standalone manga toolkit.

Modes:
  'vision_api' : multimodal LLM reads original page image + per-unit OCR manifest + glossary
  'text_api'   : text-only LLM translates OCR manifest with glossary
  'manual'     : leave translations.json untouched for human editing in review UI

Output mapping uses a closed set of style presets -> exact tested typesetting fields.
Geometry fields (box, bubble_box, ocr_ids, target, kind, uid) are NEVER modified by the model.
"""
import os, sys, json, time, base64, io, re, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib import request as ureq, error as uerr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bootstrap
from PIL import Image

STYLE_PRESETS = {
    'bubble':      dict(ts=True, white_text=False, stroke_white=False, horizontal=False, is_title=False, mode_hint='auto'),
    'dark_white':  dict(ts=True, white_text=True,  stroke_white=False, horizontal=False, is_title=False, mode_hint='white_text'),
    'halo_white':  dict(ts=True, white_text=True,  stroke_white=False, horizontal=False, is_title=False, mode_hint='lama_wide'),
    'float_black': dict(ts=True, white_text=False, stroke_white=True,  horizontal=False, is_title=False, mode_hint='halo_dark'),
    'cover_title': dict(ts=True, white_text=False, stroke_white=False, horizontal=True,  is_title=True,  mode_hint='black_text'),
    'footer_next': dict(ts=True, white_text=True,  stroke_white=False, horizontal=True,  is_title=False, mode_hint='lama_wide'),
    'skip':        dict(ts=False, white_text=False, stroke_white=False, horizontal=False, is_title=False, mode_hint='auto'),
}
MODE_HINTS = {'auto', 'white_text', 'black_text', 'halo_dark', 'lama_wide'}
ALLOWED_STYLE_KEYS = {'ts', 'zh', 'jp', 'white_text', 'stroke_white', 'horizontal', 'is_title', 'mode_hint', 'h_target'}


def build_system_prompt(profile_d, vision=True):
    g = profile_d.get('glossary', {})
    gloss_lines = '\n'.join(f'  {k} = {v}' for k, v in g.items())
    logo_ex = profile_d.get('original_title') or '作品标题'
    author_ex = profile_d.get('author') or '作者姓名'
    return f"""你是专业日漫汉化翻译编辑，负责作品《{profile_d.get('name', '')}》（原名 {profile_d.get('original_title', '')}）的翻译与贴字决策。

【强制术语表（日→中，必须严格使用下列译名，绝不使用其他音译或改换写法）】
{gloss_lines or '  （暂无）'}

【任务】
根据漫画页面原图{"（以及每个文字框的本地 OCR 参考文本与像素坐标）" if vision else "的 OCR 文本"}，为清单中的每一个 uid 输出一条处理结果。必须覆盖给定清单里的全部 uid，一个不多一个不少，uid 原样照抄。

【输出格式】只输出严格 JSON（不要 markdown 代码块、不要解释文字），结构如下：
{{
  "title": "本话中文标题（不带“第xx话”字样；只有封面底部标题能判断时填写，否则填空字符串）",
  "units": [
    {{"uid": "01_u00", "style": "skip", "jp": "核对后的日文原文", "zh": ""}},
    {{"uid": "01_u05", "style": "cover_title", "jp": "第61話 やさしい人", "zh": "第61话 温柔的人"}},
    {{"uid": "20_u02", "style": "halo_white", "jp": "殺すだけじゃない。守るために剣を抜く！", "zh": "不止为杀戮，更为守护拔剑！", "horizontal": true}}
  ]
}}

【style 预设说明（每个 unit 只能选一个 style 值）】
- "skip"：保留原图、不擦不翻，zh 填空字符串。适用于：
  * 作品 logo（如 {logo_ex}，尤其封面/扉页上的花体字作品名）、官方 X/Twitter 账号宣传头（公式X… @…）、Google Play 或应用商店广告长条、作者名（如 {author_ex}）；
  * 纯省略号/纯点线（如 ……、……。）、单独的标点气泡（如单独的 ！ 或 ！？）；
  * 直接画在黑底或插画上的手绘片假名音效字（非白底小方框的拟声词，如纯黑底上的 クラ 等描边空心拟声字）。
- "bubble"：普通白底气泡内的对话或旁白（黑字无描边）。绝大多数对话用这个。拟声词若在干净白底小框内也可翻成中文拟声词（如 カラン→咔啷、ワフ？→汪？）。
- "dark_white"：仅限纯黑或近纯黑背景格内直接印的白色台词字（黑底上的白字，如黑底上的 違う…）。译文字色白、带细黑描边。注意：浅灰底/渐变底上的白字黑边句不要用 dark_white，改用 halo_white。
- "halo_white"：插画/灰网点/渐变底上的白色字（字形本身是白色，配粗黑描边或外围深色光晕），如封面竖排宣传语、竖排旁白，以及页面底部的横向白字黑边说明旁白（横向旁白需同时输出 "horizontal": true）。擦字和重贴都按这种描边白字处理。
- "float_black"：直接压在画面网点或灰底/渐变上的黑色浮字（字周围有白晕、不在气泡里），如内心独白浮字、黑字白晕台词。重贴黑字带白描边。
- "cover_title"：封面/卷首横排话数标题（原文 第N話 XXX 或 最終話 XXX，可能分成左右相邻两个独立框如“最終話”与“友達”）。若该框只含“第N話”，zh 写“第61话”这种半角数字格式；若原文是“最終話”，zh 写“最终话”（若同框含标题则写“最终话 中文标题”）；若该框只含标题文字，zh 只写中文标题；若一个框包含全部，zh 写“第61话 标题”。is_title 与横排由系统自动设置。注意封面右侧竖排单行本宣传条（如 単行本最終⑨巻、8月7日（金）発売予定!!）属于插画上的白字黑边宣传语，要选 "halo_white" 翻译，不要 skip。
- "footer_next"：页脚右下角的“次回に続く。”（下期待续白字），zh 固定写“下回待续。”，系统按横排白字处理。
- 补充判定规则：
  * 彩图/有色插画背景上的“白色字形＋黑色描边或外发光”竖排旁白选 "halo_white"（白字黑边），不要选 "float_black"（float_black 仅用于黑色字形本身配白晕的浮字），也不要选普通黑字 "bubble"。
  * 横向矩形职务/人名介绍铭牌（原文横排、框宽明显大于框高、白底黑字，例如“职务＋人名”方框）：选 "bubble" 并同时输出 "horizontal": true，zh 在职务与人名之间用一个空格分隔（如 "公共卫生局长 埃德温·查德威克"）。

【颜色与 style 判定的关键提醒】
- 判断 style 时先看“字形本身的颜色”，再看底色：字形是白色（哪怕边缘带黑描边）且背景是黑衣/黑斗篷/纯黑格底，选 "dark_white"；只有字形本身是黑色、四周有一圈白色光晕时，才选 "float_black"。不要给白字选成黑字（会导致白字被黑字覆盖或对比度报错）。
- 紧贴画面边缘（如左侧或右侧竖栏）的竖排旁白/宣传句，若字色发白且外围有灰黑光晕、背景是灰网点或渐变而非纯黑，选 "halo_white"，不要选 "dark_white"。
- 如果底部话数标题处同时存在“大框含完整 第N話 标题”和“小框只含 第N話”两个重叠框，请都给 "cover_title"（系统会自动去重合并擦字，只贴一次），完整标题放在大框的 zh 里。
- 封面人物旁的竖排白色粗描边宣传语选 "halo_white"；页脚右下角的 次回に続く。 固定选 "footer_next"。
- 页面底部横向单行旁白若是“白字＋黑描边/黑光晕”印在浅灰网点或画面上（例如 二度目の消火。差は歴然。），选 "halo_white" 并加 "horizontal": true；只有字形本身是黑色、周围一圈白晕时才选 "float_black"。

【翻译与断句要求】
1. 先参考图片核对 OCR 可能认错的字（如 眼/眠、0番/O番、人名假名、促音和小假名），把核对后的日文写入 jp，中文写入 zh。特别注意：0番 是数字“0号”（阿拉伯数字 0，不是字母 O）。完全省略号框不要重复翻译。感叹号问号数量和原文对应（原文 ！？ 就保留 ！？，原文 ！！ 就保留 ！！，不要漏掉感叹号）。
2. 中文自然通顺、符合角色口吻；保留原文省略号节奏（统一用双省略号 ……，不要只写一个 …），不要擅自漏译或加戏。加粗台词（如 外道 等詈词）按语气准确翻。
3. 一句话跨多个相邻气泡时，按中文阅读习惯把整句自然拆到各气泡里（读者按从右往左、从上往下顺序读），每格长度均衡，避免出现 1 个字的孤列（如单独一个“哦”“人”“的”占一列）。短促感叹句拆到相邻气泡时避免重复结构助词（例如 違う…／あなたは… 译成“不对……”／“你……”，不要译成“不是……”／“你不是……”）。遇到长句孤字风险时精简措辞或调整断点，例如“更温柔的人”比“更‘温柔’的/人”好。
4. 日文引号「…」译为中文 “…” 或 『…』；书名/强调短语可用 『…』。人名前后搭配中的双竖线 ＝ 译为间隔号“·”（例如「アラン＝スミス」译为“阿伦·史密斯”这类 A·B 结构）。
5. 每格 zh 长度要与格子大小匹配：细长小气泡不要塞 12 字以上的长句；很大一格短台词（如 お前）可以只写 1～2 个字（你）。kind='free' 的浮字区域宽度较小时优先短句一两列。
6. 页脚若非“次回に続く”而是普通旁白，按 float_black 或 bubble 判断，不要硬套 footer_next。"""


def encode_page_jpeg(src_path, max_side=1600, quality=90):
    im = Image.open(src_path).convert('RGB')
    W0, H0 = im.size
    scale = min(1.0, max_side / max(im.size))
    if scale < 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=quality)
    return base64.b64encode(buf.getvalue()).decode('ascii'), W0, H0


def call_chat(cfg, messages, json_mode=True, max_tokens=8000):
    api_key = (cfg.get('api_key') or '').strip()
    base = (cfg.get('base_url') or '').strip().rstrip('/')
    model = (cfg.get('model') or '').strip()
    missing = [k for k, v in (('base_url', base), ('model', model), ('api_key', api_key)) if not v]
    if missing:
        raise RuntimeError(
            'API 未接入：config.json 缺少 ' + ', '.join(missing) +
            '。请填入兼容 OpenAI /chat/completions 格式的接口地址、模型名与 API Key（或在本地审校台「术语与设置」页填写）。'
        )
    url = base if base.endswith('/chat/completions') else base + '/chat/completions'
    payload = dict(model=model, messages=messages, max_tokens=max_tokens)
    if json_mode:
        payload['response_format'] = {'type': 'json_object'}
    extra = cfg.get('extra_body')
    if isinstance(extra, dict):
        payload.update(extra)
    else:
        # default for DeepSeek V4.1 Flash: disable long thinking chain for fast structured JSON
        if 'deepseek' in (cfg.get('model') or '').lower() or 'deepseek' in base.lower():
            payload['thinking'] = {'type': 'disabled'}

    body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + api_key}
    api_proxy = (cfg.get('api_proxy') or cfg.get('proxy') or '').strip()
    opener = ureq.build_opener(ureq.ProxyHandler({'http': api_proxy, 'https': api_proxy})) if api_proxy else ureq.build_opener()

    last_err = None
    for attempt in range(3):
        req = ureq.Request(url, data=body, headers=headers)
        try:
            with opener.open(req, timeout=int(cfg.get('api_timeout_s', 180))) as r:
                data = json.loads(r.read().decode('utf-8'))
            msg = data.get('choices', [{}])[0].get('message', {})
            content = msg.get('content') or ''
            if not content.strip():
                last_err = RuntimeError('empty model content (finish_reason=%s)' % data.get('choices', [{}])[0].get('finish_reason'))
            else:
                return content, data.get('usage', {})
        except uerr.HTTPError as e:
            detail = e.read().decode('utf-8', errors='replace')[:600]
            last_err = RuntimeError(f'API HTTP {e.code}: {detail}')
            # 4xx (except 429/408) usually not transient -> raise early
            if e.code not in (408, 409, 429) and 400 <= e.code < 500:
                raise last_err
        except Exception as e:
            last_err = e
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f'API call failed after retries: {last_err}')


def parse_json_loose(text):
    t = text.strip()
    if t.startswith('```'):
        t = re.sub(r'^```(?:json)?\s*', '', t)
        t = re.sub(r'\s*```$', '', t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find('{'), t.rfind('}')
        if i >= 0 and j > i:
            return json.loads(t[i:j + 1])
        raise


def find_page_src(src_dir, pg):
    for ext in ('.png', '.jpg', '.webp'):
        p = os.path.join(src_dir, pg + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(os.path.join(src_dir, pg))


def unit_manifest(u):
    x1, y1, x2, y2 = [int(round(v)) for v in u['box']]
    jp = u.get('jp', '')
    only_dots = not re.sub(r'[\s\.．…・!?！？]', '', jp)
    return dict(
        uid=u['uid'], kind=u['kind'], ocr_jp=jp, box=[x1, y1, x2, y2],
        w=x2 - x1, h=y2 - y1, est_white_on_dark=bool(u.get('white_text', False)),
        est_horizontal=bool(u.get('horizontal', False)), likely_dots_only=only_dots,
    )


def build_user_text(pg, units, page_w, page_h, vision=True):
    manifest = [unit_manifest(u) for u in units]
    head = f'页码：第 {int(pg)} 页。'
    if vision:
        head += f'原图原始尺寸为 {page_w}x{page_h} 像素（附图等比缩放），每个 unit 的 box 是原始图片上的 [x1,y1,x2,y2] 像素坐标，请按 box 对照图中位置判断字色、背景与是否为气泡内文字。'
    else:
        head += '根据 OCR 文本和框宽高（w 宽、h 高，像素）判断该翻或跳过（logo/广告/作者名/省略号跳过；普通竖排对话 bubble）。'
    return head + f'\n本页共有 {len(units)} 个 uid，units 数组必须恰好输出 {len(units)} 条（一个 uid 一条，不得合并），uid 清单：' + json.dumps([u['uid'] for u in units], ensure_ascii=False) + '\n本页文字框清单 JSON：\n' + json.dumps(manifest, ensure_ascii=False)


def normalize_units_payload(obj):
    """Accept {'units': [...]} or {'units': {uid: {...}}} or bare list/dict; return {uid: entry_dict}."""
    raw = obj.get('units', obj) if isinstance(obj, dict) else obj
    out = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                e = dict(v); e.setdefault('uid', k); out[e['uid']] = e
    elif isinstance(raw, list):
        for e in raw:
            if isinstance(e, dict) and e.get('uid'):
                out[str(e['uid'])] = e
    return out


def merge_entries_into_page(page_units, entries_by_uid, stats_warn, pg):
    """Apply model entries onto template units with strict whitelist + geometry protection."""
    for u in page_units:
        uid = u['uid']
        e = entries_by_uid.get(uid)
        if e is None:
            continue
        style = e.get('style')
        if style not in STYLE_PRESETS:
            style = 'skip' if e.get('ts') is False else 'bubble'
        # Code-level guarantee: bottom cover line carrying "第N話/第N话" is always a cover title
        import unicodedata
        nfkc_jp0 = unicodedata.normalize('NFKC', str(e.get('jp') or u.get('jp') or ''))
        nfkc_zh0 = unicodedata.normalize('NFKC', str(e.get('zh') or ''))
        bx0 = u.get('box') or [0, 0, 0, 0]
        pg_num0 = int(pg) if str(pg).isdigit() else 99
        if (pg_num0 <= 5 and len(bx0) == 4
                and (re.search(r'(第\s*\d+(?:\.\d+)?\s*話|最終話)', nfkc_jp0) or re.search(r'(第\s*\d+(?:\.\d+)?\s*话|最终话)', nfkc_zh0))):
            style = 'cover_title'
        fields = dict(STYLE_PRESETS[style])

        zh = e.get('zh', '')
        if not isinstance(zh, str):
            zh = str(zh or '')
        zh = zh.strip()
        if zh and style == 'cover_title':
            zh = zh.replace('最終話', '最终话').replace('最終话', '最终话')
            zh = zh.replace('「', ' ').replace('」', ' ').replace('『', ' ').replace('』', ' ')
            zh = re.sub(r'\s+', ' ', zh.replace('ー', '').replace('　', ' ')).strip(' 「」『』【】[]')
        elif zh:
            # normalize to clean CJK manga punctuation; remove ALL whitespace/newlines for vertical bubbles
            zh = re.sub(r'\s+', '', zh).replace('　', '').replace('ー', '')
            zh = zh.replace('...', '…')
            zh = re.sub(r'…{2,}', '……', zh)
            zh = re.sub(r'(?<![…])…(?![…])', '……', zh)
            zh = zh.replace('!', '！').replace('?', '？')
            zh = zh.replace('“', '「').replace('”', '」').replace('『', '「').replace('』', '」')  # clean vertical corner quotes
        jp = e.get('jp')
        if isinstance(jp, str) and jp.strip():
            u['jp'] = jp.strip()

        if fields['ts'] and not zh:
            # safety: never erase a bubble and leave it blank due to missing text
            style = 'skip'
            fields = dict(STYLE_PRESETS['skip'])
            stats_warn.append(f'P{pg} {uid}: ts=True but empty zh -> switched to skip (keep original)')
        u['ts'] = fields['ts']
        u['zh'] = zh if u['ts'] else ''
        if u['ts'] and '\ufffd' in u['zh']:
            stats_warn.append(f'P{pg} {uid}: zh 含乱码替换符 U+FFFD，需人工核对译文（可能是专有名词识别中断）')

        if style in ('cover_title', 'footer_next'):
            for k in ('white_text', 'stroke_white', 'is_title', 'mode_hint'):
                u[k] = fields[k]
            u['horizontal'] = fields['horizontal']
            bh0 = max(1, int(bx0[3]) - int(bx0[1])) if len(bx0) == 4 else 120
            if style == 'footer_next':
                h_def = 34
            elif re.match(r'^第\d+(?:\.\d+)?话', u['zh']):
                h_def = min(80, max(44, int(bh0 * 0.42)))
            else:
                h_def = min(80, max(52, int(bh0 * 0.38)))
            u['h_target'] = int(e.get('h_target') or h_def)
            u['h_target'] = max(18, min(80, u['h_target']))
        else:
            for k in ('white_text', 'stroke_white', 'is_title', 'mode_hint'):
                u[k] = fields[k]
            # preserve template's wide-free-text horizontal flag unless model explicitly specifies horizontal
            bw0 = (bx0[2] - bx0[0]) if len(bx0) == 4 else 0
            bh1 = (bx0[3] - bx0[1]) if len(bx0) == 4 else 1
            wide_label = (style == 'bubble' and e.get('horizontal') is True and bw0 > bh1 * 1.35)
            if wide_label:
                u['horizontal'] = True
                u['h_target'] = int(e.get('h_target') or min(34, max(22, int(bh1 * 0.32))))
            elif isinstance(e.get('horizontal'), bool) and style in ('float_black', 'dark_white', 'halo_white'):
                u['horizontal'] = e['horizontal']
            elif style in ('float_black', 'dark_white', 'halo_white'):
                u['horizontal'] = bool(u.get('horizontal', False))
            else:
                u['horizontal'] = fields['horizontal']

        # allow minor explicit overrides from model if sane, then enforce consistency
        if 'mode_hint' in e and e['mode_hint'] in MODE_HINTS and u['ts']:
            u['mode_hint'] = e['mode_hint']
        if u['white_text']:
            u['stroke_white'] = False
        if u['is_title']:
            u['horizontal'] = True


def _norm_jp_cmp(s):
    return re.sub(r'[\s「」『』“”"\'、。，,.…．・！？!?ー\-—~～:：;；()（）\[\]【】]', '', str(s or ''))


def _jp_similarity(a, b):
    """Multiset character overlap ratio relative to shorter string (0..1)."""
    import collections as _c
    sa = _norm_jp_cmp(a)
    sb = _norm_jp_cmp(b)
    if not sa or not sb:
        return 0.0
    ca, cb = _c.Counter(sa), _c.Counter(sb)
    common = sum(min(ca[k], cb[k]) for k in ca.keys() & cb.keys())
    return common / max(1, min(len(sa), len(sb)))


def dedup_overlapping_units(trans, stats_notes):
    """Merge overlapping duplicate OCR groups so we never paste two texts over one another.

    Only merges boxes that are genuinely the SAME text (high overlap AND text similarity, or
    adjacent split cover-title fragments). Never merges a tall box containing a different short
    text into the short text (which used to erase skipped bubbles/neighbour SFX via ocr_ids union).
    Keeper absorbs loser's ocr_ids and marks loser['_merged_into'] so cleaner knows its ink IS erased.
    """
    def area(b):
        return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))

    def overlap_area(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        return max(0, ix2 - ix1) * max(0, iy2 - iy1)

    for pg, units in trans.items():
        merged_any = True
        while merged_any:
            merged_any = False
            for i in range(len(units)):
                for j in range(i + 1, len(units)):
                    a, b = units[i], units[j]
                    if not (a.get('ts') and b.get('ts')):
                        continue
                    ov = overlap_area(a['box'], b['box'])
                    ratio = ov / min(area(a['box']), area(b['box']))
                    if ratio < 0.85:
                        continue
                    sim = _jp_similarity(a.get('jp'), b.get('jp'))
                    area_ratio = max(area(a['box']), area(b['box'])) / min(area(a['box']), area(b['box']))
                    same_text = (sim >= 0.55 and area_ratio <= 2.4) or (sim >= 0.75 and area_ratio <= 4.0)
                    both_title = bool(a.get('is_title') and b.get('is_title'))
                    if not ((both_title and ratio >= 0.6 and sim >= 0.4) or same_text):
                        continue
                    # keep fuller translation, tie-break larger area
                    ka, kb = len(str(a.get('zh') or '')), len(str(b.get('zh') or ''))
                    keep, drop = (a, b) if (ka, area(a['box'])) >= (kb, area(b['box'])) else (b, a)
                    if not keep.get('zh') and drop.get('zh'):
                        keep['zh'] = drop['zh']
                    keep['ocr_ids'] = sorted(set(list(keep.get('ocr_ids', [])) + list(drop.get('ocr_ids', []))))
                    x1 = min(keep['box'][0], drop['box'][0]); y1 = min(keep['box'][1], drop['box'][1])
                    x2 = max(keep['box'][2], drop['box'][2]); y2 = max(keep['box'][3], drop['box'][3])
                    keep['box'] = [x1, y1, x2, y2]
                    drop['ts'] = False
                    drop['zh'] = ''
                    drop['is_title'] = False
                    drop['_merged_into'] = keep['uid']
                    stats_notes.append(f'P{pg}: 合并重叠重复框 {drop["uid"]} -> {keep["uid"]}（相似度 {sim:.2f}，合并擦字框列表）')
                    merged_any = True
                    break
                if merged_any:
                    break

        # Merge adjacent split horizontal cover-title boxes on the same row (e.g. 最終話 + 友達)
        merged_adj = True
        while merged_adj:
            merged_adj = False
            titles = [u for u in units if u.get('ts') and u.get('is_title')]
            for i in range(len(titles)):
                for j in range(i + 1, len(titles)):
                    a, b = titles[i], titles[j]
                    ax1, ay1, ax2, ay2 = a['box']
                    bx1, by1, bx2, by2 = b['box']
                    v_ov = min(ay2, by2) - max(ay1, by1)
                    min_h = max(1, min(ay2 - ay1, by2 - by1))
                    gap = max(ax1, bx1) - min(ax2, bx2)
                    if v_ov > 0.5 * min_h and -10 <= gap < 60:
                        left, right = (a, b) if ax1 <= bx1 else (b, a)
                        left['ocr_ids'] = sorted(set(list(left.get('ocr_ids', [])) + list(right.get('ocr_ids', []))))
                        left['box'] = [min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2)]
                        lz = (left.get('zh') or '').strip()
                        rz = (right.get('zh') or '').strip()
                        if rz and rz not in lz:
                            left['zh'] = (lz + ' ' + rz).strip() if lz else rz
                        left['h_target'] = max(int(left.get('h_target') or 38), int(right.get('h_target') or 38))
                        right['ts'] = False
                        right['zh'] = ''
                        right['is_title'] = False
                        right['_merged_into'] = left['uid']
                        stats_notes.append(f'P{pg}: 合并相邻标题框 {right["uid"]} -> {left["uid"]}')
                        merged_adj = True
                        break
                if merged_adj:
                    break


def _jp_containment(child_jp, parent_jp):
    """Fraction of normalized multiset characters of child present in parent (0..1)."""
    import collections as _c
    sc = _norm_jp_cmp(child_jp)
    sp = _norm_jp_cmp(parent_jp)
    if not sc:
        return 0.0
    cc, cp = _c.Counter(sc), _c.Counter(sp)
    common = sum(min(cc[k], cp.get(k, 0)) for k in cc.keys())
    return common / max(1, len(sc))


def _box_overlap_area(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def reconcile_ocr_ownership(trans, ocr):
    """Disambiguate OCR indices shared between ts=True and ts=False units.

    - Sub-fragment duplicate: v.ts=False's jp is >=70% contained in u.ts=True's jp (and boxes overlap):
      model translated v's words inside u and skipped redundant duplicate v -> mark v['_absorbed_by']=u.uid
      so u erases oi once and v does not block erasure.
    - Independent skipped text: v.ts=False has its own Japanese not covered by u.jp (e.g. 'はぁ' bubble):
      protect oi from erasure; remove oi from u's ocr_ids (when u has other boxes left) and shrink u.box
      to union of remaining ocr boxes so layout anchor, QA center and cleaner all agree.
    Returns list of note strings.
    """
    import collections as _c
    notes = []
    for pg, units in trans.items():
        if pg not in ocr:
            continue
        page_ocr = ocr[pg]

        # Step 1: classify every shared oi per (u, v) pair into absorbed sub-fragment vs protected independent
        for u in units:
            if not u.get('ts') or not (u.get('zh') or '').strip():
                continue
            u_jp = u.get('jp') or ''
            ids = list(u.get('ocr_ids', []))
            drop_ids = []
            for oi in ids:
                if not (isinstance(oi, int) and 0 <= oi < len(page_ocr)):
                    continue
                ob = page_ocr[oi]['box']
                claimants_false = [v for v in units if not v.get('ts') and not v.get('_merged_into')
                                   and not v.get('_absorbed_by') and oi in v.get('ocr_ids', [])]
                if not claimants_false:
                    continue
                protected_by = []
                for v in claimants_false:
                    v_jp = v.get('jp') or ''
                    contain = _jp_containment(v_jp, u_jp)
                    ov = _box_overlap_area(ob, u['box'])
                    area_o = max(1.0, (ob[2] - ob[0]) * (ob[3] - ob[1]))
                    if contain >= 0.70 and (ov / area_o) >= 0.25:
                        v['_absorbed_by'] = u['uid']
                        notes.append(f'P{pg} {v["uid"]} -> {u["uid"]}: ts=False 子句为 ts=True 主句子集(包含度{contain:.2f})，由主句统一擦翻')
                    else:
                        protected_by.append(v['uid'])
                if protected_by:
                    drop_ids.append((oi, protected_by))

            if drop_ids:
                bad_set = {d[0] for d in drop_ids}
                good_ids = [oi for oi in ids if oi not in bad_set]
                if good_ids:
                    u['ocr_ids'] = sorted(good_ids)
                    u['box'] = _union_ocr_boxes(page_ocr, u['ocr_ids'], u['box'])
                    notes.append(f'P{pg} {u["uid"]}: 擦字移除独立保留单元 OCR {sorted(bad_set)}，仅擦 {u["ocr_ids"]}')
                else:
                    # u has no non-protected ocr_ids left: protect independent ts=False text, and drop u to ts=False
                    # to avoid erasing untranslated neighbouring Japanese.
                    u['ts'] = False
                    u['zh'] = ''
                    u['_dropped_overlap_skip'] = True
                    notes.append(f'P{pg} {u["uid"]}: 全部 OCR 框均属独立 ts=False 保留单元({drop_ids})，为避免误擦保留原文改本单元为 ts=False')
    return notes


def _union_ocr_boxes(page_ocr, ids, fallback):
    bs = [page_ocr[i]['box'] for i in ids if isinstance(i, int) and 0 <= i < len(page_ocr)]
    if not bs:
        return list(fallback)
    return [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]


def translate_work_root(work_root, profile_path, mode='vision_api', on_progress=None):
    t0 = time.time()
    profile_d = bootstrap.load_profile(profile_path)
    cfg = bootstrap.load_config()
    tr_path = os.path.join(work_root, 'translations.json')
    draft_path = os.path.join(work_root, 'translations_draft.json')
    if os.path.exists(draft_path):
        trans = json.load(open(draft_path, encoding='utf-8'))
    elif os.path.exists(tr_path):
        trans = json.load(open(tr_path, encoding='utf-8'))
    else:
        raise RuntimeError(f'未找到 {tr_path} 或 {draft_path}，请先运行 prepare')

    src_dir = find_src_dir_for_work(work_root)

    def report(msg):
        print(msg, flush=True)
        if on_progress:
            try:
                on_progress(msg)
            except Exception:
                pass

    if mode == 'manual':
        report('manual 模式：保留 translations.json 供人工编辑')
        return dict(title='', translated_units=0, mode=mode, seconds=0.0)

    sys_prompt = build_system_prompt(profile_d, vision=(mode == 'vision_api'))
    pages = sorted(trans.keys())
    non_empty_pages = [pg for pg in pages if any(u.get('ts', True) for u in trans[pg])]
    cache_dir = os.path.join(work_root, 'page_tr_cache')
    os.makedirs(cache_dir, exist_ok=True)
    prompt_ver = int(profile_d.get('prompt_version', 2))
    stats_warn = []
    stats_notes = []
    usage_total = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0, 'calls': 0, 'cache_hits': 0}
    lock = threading.Lock()
    results = {}
    book_title = ''

    def process_page(pg):
        units = trans[pg]
        expected = {u['uid'] for u in units}
        cache_fp = os.path.join(cache_dir, f'{pg}.json')
        if os.path.exists(cache_fp):
            try:
                cobj = json.load(open(cache_fp, encoding='utf-8'))
                if (cobj.get('prompt_ver') == prompt_ver and cobj.get('mode', 'vision_api') == mode
                        and isinstance(cobj.get('entries'), dict)
                        and not (expected - set(cobj['entries'].keys()))):
                    with lock:
                        usage_total['cache_hits'] += 1
                        results[pg] = (cobj['entries'], cobj.get('pg_title', ''), set(cobj.get('still_missing') or []), 0.0)
                    return
            except Exception:
                pass
        if mode == 'machine':
            import machine_translate
            proxy = (cfg.get('api_proxy') or cfg.get('proxy') or '').strip() or None
            t_p = time.time()
            mt_entries, mt_failed, _bk = machine_translate.translate_units(
                units, proxy=proxy, max_workers=cfg.get('mt_concurrency', 4), timeout=20,
            )
            still_missing = set(mt_failed)
            for muid in still_missing:
                stats_warn.append(f'P{pg} {muid}: 免费机翻接口请求失败 -> 保守保留原图 (ts=False)')
            dt_p = round(time.time() - t_p, 2)
            try:
                tmp_fp = cache_fp + f'.tmp.{os.getpid()}'
                with open(tmp_fp, 'w', encoding='utf-8') as cf:
                    json.dump(dict(prompt_ver=prompt_ver, mode=mode, entries=mt_entries, pg_title='', still_missing=sorted(still_missing)), cf, ensure_ascii=False)
                os.replace(tmp_fp, cache_fp)
            except Exception:
                pass
            with lock:
                usage_total['calls'] += 1
                results[pg] = (mt_entries, '', still_missing, dt_p)
            return

        cfg_local = dict(cfg)
        if mode == 'text_api':
            cfg_local['model'] = cfg.get('text_model') or cfg.get('model')
        if mode == 'vision_api':
            b64, W0, H0 = encode_page_jpeg(find_page_src(src_dir, pg))
            u_content = [
                {'type': 'text', 'text': build_user_text(pg, units, W0, H0, vision=True)},
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64}},
            ]
        else:
            u_content = build_user_text(pg, units, 0, 0, vision=False)

        msgs = [
            {'role': 'system', 'content': sys_prompt},
            {'role': 'user', 'content': u_content},
        ]
        t_p = time.time()
        content, usage = call_chat(cfg_local, msgs, json_mode=True)
        obj = parse_json_loose(content)
        entries = normalize_units_payload(obj)

        expected = {u['uid'] for u in units}
        missing = expected - set(entries.keys())
        # targeted retry for missing uids (up to 2 attempts)
        for _ in range(2):
            if not missing:
                break
            miss_units = [u for u in units if u['uid'] in missing]
            retry_txt = '上一次输出漏掉了以下 uid，请只为这些 uid 输出补全 JSON（同样的格式和规则）：\n' + build_user_text(pg, miss_units, 0, 0, vision=False)
            rmsgs = msgs + [{'role': 'assistant', 'content': content}, {'role': 'user', 'content': retry_txt}]
            rcontent, rusage = call_chat(cfg_local, rmsgs, json_mode=True)
            for k, v in usage.items():
                if isinstance(v, int):
                    usage.setdefault(k, 0)
            for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                usage[k] = usage.get(k, 0) + (rusage.get(k, 0) or 0)
            content = content  # keep base
            entries.update(normalize_units_payload(parse_json_loose(rcontent)))
            missing = expected - set(entries.keys())

        still_missing = expected - set(entries.keys())
        for muid in still_missing:
            stats_warn.append(f'P{pg} {muid}: 模型两次补问仍漏返 -> 保守保留原图 (ts=False)')

        # glossary adherence auto-fix (one cheap text-only batch if mismatches exist)
        gloss = profile_d.get('glossary', {})
        mismatches = []
        for u in units:
            uid = u['uid']
            e = entries.get(uid)
            if not e or e.get('style') == 'skip':
                continue
            zh = str(e.get('zh') or '')
            jp_ref = str(e.get('jp') or u.get('jp') or '')
            for gk, gv in gloss.items():
                if gk and gv and gk in jp_ref and len(gk) >= 2 and gv not in zh:
                    mismatches.append(dict(uid=uid, jp=jp_ref, old_zh=zh, must_use=gk + '=' + gv))
                    break
        if mismatches:
            fix_prompt = (
                '以下译文没有严格使用指定术语译名，请在保持原意与简洁长度的前提下修正 zh（仅返回修改过的项，JSON {"units":[{"uid":"...","zh":"..."}]}）：\n'
                + json.dumps(mismatches, ensure_ascii=False)
            )
            try:
                fcontent, fuse = call_chat(cfg, [{'role': 'system', 'content': '你是术语校对器，只输出严格 JSON。'}, {'role': 'user', 'content': fix_prompt}], json_mode=True, max_tokens=2000)
                for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                    usage[k] = usage.get(k, 0) + (fuse.get(k, 0) or 0)
                fmap = normalize_units_payload(parse_json_loose(fcontent))
                for uid, fe in fmap.items():
                    if uid in entries and fe.get('zh'):
                        entries[uid]['zh'] = str(fe['zh']).strip()
                report(f'P{pg}: 术语一致性自动修正 {len(mismatches)} 处')
            except Exception as ex:
                report(f'P{pg}: 术语修正请求跳过（{ex}）')

        pg_title = obj.get('title') if isinstance(obj, dict) else ''
        dt_p = round(time.time() - t_p, 2)
        try:
            tmp_fp = cache_fp + f'.tmp.{os.getpid()}'
            with open(tmp_fp, 'w', encoding='utf-8') as cf:
                json.dump(dict(prompt_ver=prompt_ver, mode=mode, entries=entries, pg_title=pg_title, still_missing=sorted(still_missing)), cf, ensure_ascii=False)
            os.replace(tmp_fp, cache_fp)
        except Exception:
            pass
        with lock:
            for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                usage_total[k] += int(usage.get(k) or 0)
            usage_total['calls'] += 1
            results[pg] = (entries, pg_title, still_missing, dt_p)

    conc = max(1, min(12, int(cfg.get('api_concurrency', 6))))
    if mode == 'machine':
        report(f'开始免费机翻（无需 API Key，效果仅供粗读参考）：{len(non_empty_pages)} 个有文字页，并发 {conc}')
    else:
        report(f'开始 {mode} 翻译：{len(non_empty_pages)} 个有文字页，并发 {conc}，模型 {cfg.get("model")}')
    done_n = 0
    failed_pages = []
    with ThreadPoolExecutor(max_workers=conc) as ex:
        futs = {ex.submit(process_page, pg): pg for pg in non_empty_pages}
        for fut in as_completed(futs):
            pg = futs[fut]
            try:
                fut.result()
                done_n += 1
                r = results[pg]
                report(f'翻译进度 {done_n}/{len(non_empty_pages)}：P{pg} 完成（{r[3]}s，{len(r[0])} 条）')
            except Exception as e:
                done_n += 1
                failed_pages.append(pg)
                report(f'警告：P{pg} 翻译请求失败（{e}），该页保留原图不擦字（可在审校台补翻）')
                results[pg] = (None, '', set(u['uid'] for u in trans[pg]), 0.0)
                stats_warn.append(f'P{pg}: API translation failed -> keep original image: {e}')

    if non_empty_pages and len(failed_pages) == len(non_empty_pages):
        if mode == 'machine':
            raise RuntimeError(f'全部 {len(failed_pages)} 个文字页的免费机翻请求均失败（机翻接口可能限流或当前网络不可达）。可换网络/配置代理重试，或改用 API 翻译。失败页：{sorted(failed_pages)}')
        raise RuntimeError(f'全部 {len(failed_pages)} 个文字页的翻译 API 请求均失败，已中止以避免产出未翻译 PDF。请检查 config.json 的 api_key / base_url / model 或网络连接。失败页：{sorted(failed_pages)}')

    # apply results onto template safely
    for pg in non_empty_pages:
        entries, pg_title, missing, dt_p = results.get(pg, (None, '', set(), 0.0))
        if entries is None:
            entries = {u['uid']: {'style': 'skip', 'zh': '', 'jp': u['jp']} for u in trans[pg]}
        if not book_title and isinstance(pg_title, str) and pg_title.strip():
            book_title = pg_title.strip()
        merge_entries_into_page(trans[pg], entries, stats_warn, pg)

    dedup_overlapping_units(trans, stats_notes)
    ocr_p = os.path.join(work_root, 'ocr.json')
    if os.path.exists(ocr_p):
        try:
            ocr_d = json.load(open(ocr_p, encoding='utf-8'))
            stats_notes.extend(reconcile_ocr_ownership(trans, ocr_d))
        except Exception as ex:
            stats_notes.append(f'reconcile_ocr_ownership 跳过: {ex}')

    json.dump(trans, open(tr_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    if not book_title:
        # Fallback: extract from cover units like "第65话 斩" even if model left title empty
        for pg in sorted(trans.keys()):
            for u in trans[pg]:
                z = u.get('zh') or ''
                if z and re.match(r'^第\s*\d+\s*话\s*\S+', z) and (u.get('is_title') or pg == '01'):
                    cand = re.sub(r'^第\s*\d+\s*话\s*', '', z).strip(' 「」『』《》')
                    if cand:
                        book_title = cand
                        break
            if book_title:
                break

    if book_title:
        book_title = re.sub(r'^第\d+话\s*', '', book_title).strip().strip(' 「」『』《》')
        meta_p = os.path.join(work_root, 'meta.json')
        meta = json.load(open(meta_p, encoding='utf-8')) if os.path.exists(meta_p) else {}
        meta['title'] = book_title
        json.dump(meta, open(meta_p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    n_ts = sum(1 for us in trans.values() for u in us if u.get('ts'))
    dt = round(time.time() - t0, 2)
    used_model = 'free-machine-translation' if mode == 'machine' else cfg.get('model')
    stats_out = dict(mode=mode, model=used_model, seconds=dt, usage=usage_total,
                     ts_units=n_ts, warnings=stats_warn, notes=stats_notes, title=book_title)
    json.dump(stats_out, open(os.path.join(work_root, 'translate_stats.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    report(f'{mode} 翻译完成：总耗时 {dt}s，贴字 {n_ts} 单元，token 用量 prompt={usage_total["prompt_tokens"]} completion={usage_total["completion_tokens"]}，警告 {len(stats_warn)} 条')
    return dict(title=book_title, translated_units=n_ts, mode=mode, seconds=dt,
                usage=usage_total, warnings=stats_warn)


def find_src_dir_for_work(work_root):
    meta_p = os.path.join(work_root, 'meta.json')
    if os.path.exists(meta_p):
        meta = json.load(open(meta_p, encoding='utf-8'))
        if meta.get('src') and os.path.isdir(meta['src']):
            return meta['src']
    # convention: ROOT/sources/<work>/ch<N> matching runs/<work>/ch<N> or ch<N>_v2
    rel = os.path.relpath(work_root, os.path.join(bootstrap.ROOT, 'runs'))
    parts = rel.split(os.sep)
    if len(parts) >= 2 and re.match(r'^ch\d+', parts[1]):
        ch_num = re.match(r'^ch(\d+)', parts[1]).group(1)
        cand = os.path.join(bootstrap.ROOT, 'sources', parts[0], f'ch{ch_num}')
        if os.path.isdir(cand):
            return cand
    raise RuntimeError(f'无法定位源图目录（请在 work_root/meta.json 写入 src 路径）：{work_root}')
