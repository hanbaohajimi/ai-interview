import re

from django import template
from django.utils.html import conditional_escape, format_html
from django.utils.safestring import mark_safe

register = template.Library()

@register.filter
def get_item(lst, index):
    """获取列表中的指定索引项"""
    try:
        return lst[index]
    except (IndexError, TypeError):
        return None

@register.filter
def pprint(obj):
    """格式化打印对象"""
    import json
    try:
        if isinstance(obj, dict):
            return json.dumps(obj, ensure_ascii=False, indent=2)
        else:
            return str(obj)
    except:
        return str(obj)


@register.filter
def render_recommendation_links(value):
    """把建议文本中的 Markdown 链接或裸 URL 渲染为可点击链接。"""
    text = "" if value is None else str(value)
    pattern = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)|(https?://[^\s<>()]+)")

    parts = []
    last_index = 0
    for match in pattern.finditer(text):
        if match.start() > last_index:
            parts.append(conditional_escape(text[last_index:match.start()]))

        label = match.group(1) or match.group(3)
        url = match.group(2) or match.group(3)
        parts.append(
            format_html(
                '<a href="{}" target="_blank" rel="noopener noreferrer" class="text-indigo-600 hover:text-indigo-700 underline underline-offset-2 break-all">{}</a>',
                url,
                label,
            )
        )
        last_index = match.end()

    if last_index < len(text):
        parts.append(conditional_escape(text[last_index:]))

    rendered = "".join(str(part) for part in parts).replace("\n", "<br>")
    return mark_safe(rendered)

