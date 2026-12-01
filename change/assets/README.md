# 平水韵数据

`pingshui.json` 由中文维基文库《平水韻》[修订 8264804](https://zh.wikisource.org/w/index.php?title=%E5%B9%B3%E6%B0%B4%E9%9F%BB&oldid=8264804) 整理。维基文库页面的贡献者文本依 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 提供。本目录中的派生韵表采用相同许可。

提取 106 个韵部的主字表，加入 OpenCC 简体映射，保留字在多个韵部中的读法。正文的词韵补录与注释在提取时跳过。重建所需的 OpenCC Python 包为 `opencc-python-reimplemented==0.1.7`。

```bash
curl -fL 'https://zh.wikisource.org/w/index.php?title=%E5%B9%B3%E6%B0%B4%E9%9F%BB&oldid=8264804&action=raw' -o pingshui.wiki
python scripts/build_lexicon.py pingshui.wiki
```
