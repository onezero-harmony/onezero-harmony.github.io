# OneZero

使用 Hugo + PaperMod 的双语技术博客。

## 本地预览

需要 Hugo **0.158.0 或更高版本**；本次使用 0.170.1 验证。

```sh
git submodule update --init --recursive
hugo server --disableFastRender
```

打开 <http://localhost:1313/>，中文首页为 <http://localhost:1313/zh/>。

```sh
hugo --minify --cleanDestinationDir
```

构建产物位于 `public/`，已加入 `.gitignore`。目前 `baseURL` 指向
`https://onezero-harmony.github.io/`；将来使用其他仓库或域名时需同步调整。

## 内容与定制

- 正式文章：`content/posts/why-fp8-breaks-gated-deltanet/index.zh.md`。
- 原 Transformer 占位文章：`examples/transformer/`，保留作写作示例，不参与构建。
- 样式：`assets/css/extended/onezero.css`。
- 页面模板：`layouts/`；扩展钩子采用新版 Hugo 的 `layouts/_partials/`。
- 公式：`static/vendor/katex/` 中的 KaTeX 0.16.22，包含字体和 MIT 许可证，无外部 CDN 依赖。

保留英文默认首页与 `/zh/` 中文路径。某个语言没有正式文章时，首页、博客列表、归档、搜索和 RSS 会展示另一语言的文章，链接仍指向原文，不创建虚构的译文。

文章设置 `math: true` 即启用公式。Markdown 中允许作者编写 HTML，以支持 `<details>` 折叠推导；内容应来自可信作者。

所有定制都在主题目录之外；`themes/PaperMod` 子模块保持原样。导航暂时收起没有内容的 Notes / Projects，之后可在 `hugo.toml` 中恢复。

## 版式参考

- [Lil’Log](https://lilianweng.github.io/)：同为 PaperMod，参考文章优先的首页组织和长文层次；公开仓库主要提供生成后的网页，已核对其实际 HTML 和 CSS。
- [PaperMod 官方示例](https://adityatelange.github.io/hugo-PaperMod/)：参考搜索、双语与主题扩展方式。
- [Eugene Yan](https://eugeneyan.com/)：参考简洁介绍与文章列表的信息组织。

本站的绿色配色、首页二进制数字插图、文章侧边目录和移动端细节为项目内定制。
