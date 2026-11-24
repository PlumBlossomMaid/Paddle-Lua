# docs/web —— paddle.lua 官网(文档站)

纯静态文档站:**markdown 源 → 纯静态 HTML**。零 Python、零 JS、零 CDN,
任意静态托管(GitHub Pages / 对象存储 / nginx)直接部署。

## 结构

```
docs/web/
├── src/                ← markdown 源(手写内容 + 生成的 API 页)
│   ├── index.md        首页
│   ├── install.md      安装
│   ├── api/            API 参考(部分自动生成,页头标注)
│   └── tutorials/      教程
└── site/               ← 构建产物(纯静态 HTML,直接部署这个目录)
```

## 构建

仓库根目录执行(需要 Lua 5.1+ 与 lfs,Penlight 自带):

```bash
lua tools/gen/gen_api_docs.lua   # 从源码 argrule schema 生成 API 参考页
lua tools/gen/gen_site.lua        # 渲染 site/
lua tools/ci/check_site_links.lua # 链接检查(死链即失败)
```

三条合成一行:

```bash
lua tools/gen/gen_api_docs.lua && lua tools/gen/gen_site.lua && lua tools/ci/check_site_links.lua
```

本地预览(任意静态服务器):

```bash
python -m http.server 8899 --directory docs/web/site
```

## 改内容

- **手写页**:直接改 `src/**/*.md`
- **API 参考页**(页头标 ⚙):**不要手改** —— 它们从 `lua/paddle/*.lua` 的
  argrule schema(每条规则带 `doc=` 字段)自动生成。改 API 文档 = 改源码里的
  `doc` 字段,再重跑 `gen_api_docs.lua`
- 生成器本身:`tools/gen/gen_site.lua`(markdown→HTML)、
  `tools/gen/gen_api_docs.lua`(argrule schema→API markdown)

## 部署

`docs/web/site/` 就是完整站点(纯 HTML + 一个 CSS):

- **GitHub Pages**:repo Settings → Pages → 选 `docs/web/site` 目录(或 main
  分支 `/docs/web/site` 路径)
- **对象存储/CDN**:把 `site/` 目录内容上传到 bucket 根
- **自建 nginx**:`root` 指向 `site/` 的绝对路径即可

产物 commit 进仓库,因此部署方**不需要装 Lua**——直接取 `site/` 即可。

## 约定

- 站内链接写 `.md`,生成时自动改写为 `.html`
- 生成文件头部统一标注来源,与 `AGENTS.md` §8.3 的生成物纪律一致
- 本目录属"面向最终用户的网站"新用途,已在 `AGENTS.md` §6 登记
