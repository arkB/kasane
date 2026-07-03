# kasane — Claude Code / Codex / OpenCode 向け長期記憶システム

Claude Code / Codex / OpenCode のセッション間で会話の記憶を永続化するシステム。

## Quick Start

```bash
# 依存パッケージをインストール
uv sync

# 埋め込みモデルを事前ダウンロード
# 初回はモデル取得や初期化に時間とディスク容量がかかる
uv run kasane warmup

# 保存済みメモリの状態を確認
uv run kasane stats

# 過去の会話を検索
uv run kasane search --query "Tailscale 設定"
```

## 使い方

### 使い方は 2 種類ある

1. ユーザーが明示的に `kasane` を使って過去の記憶を検索する
2. Claude Code / Codex / OpenCode 自体が、継続タスクの開始時に `kasane` を参照する

### 1. ユーザーが `kasane` を使う場合

#### 共通

- CLI では `search` で検索する
- DB は共通なので、Claude Code / Codex / OpenCode の記憶を横断して引ける

```bash
# 基本検索（デフォルト top_k=5）
uv run kasane search --query "Tailscale の設定方法"

# 結果数を変更
uv run kasane search --query "Python 非同期処理" --top-k 10
```

#### Claude Code

- `CLAUDE.md` に `/memory` を定義しておくと使いやすい

```text
## カスタムコマンド
/memory <query> — kasane を検索して関連する過去の会話を取得する。
実行: cd /path/to/kasane && uv run kasane search --query "<query>"
```

#### Codex

- MCP サーバー `src/kasane/mcp_server.py` 経由で `search_memories` と `memory_stats` を使う

#### OpenCode

- `kasane search` を直接呼ぶか、custom command `/memory` を作って呼ぶ

### 2. エージェント自体が `kasane` を使う場合

#### 共通

- 継続タスク、以前決めた方針の確認、過去に触った設定の再開のような依頼で、作業開始時に `kasane` を参照する運用にする
- 単発タスクでは無理に検索しない
- 保存は自動化し、参照ルールは各エージェントの instruction ファイルに書くのがおすすめ

#### Claude Code

- 既存の履歴は `import-claude` で一括取り込みする
- 常用時の自動保存は統合 watcher `watch-all` で行う（hooks は不要）
- 親 workspace の `CLAUDE.md` に「継続タスクでは開始時に `kasane` を参照する」ルールを書くのがおすすめ

```bash
# 既存の Claude Code セッションを一括取り込み
uv run kasane import-claude

# 常駐監視では Claude Code / Codex / OpenCode を 1 プロセスでまとめて監視する
uv run kasane watch-all --interval 30
```

#### Codex

- 既存の履歴は `import-codex` で一括取り込みする
- 常用時の自動保存は統合 watcher `watch-all` で行う
- 親 workspace の `AGENTS.md` に「継続タスクでは開始時に `kasane` を参照する」ルールを書くのがおすすめ

```bash
# 既存の Codex セッションを一括取り込み
uv run kasane import-codex

# 常駐監視では Claude Code / Codex / OpenCode を 1 プロセスでまとめて監視する
uv run kasane watch-all --interval 30
```

#### OpenCode

- 既存の履歴は `import-opencode` で一括取り込みする
- 常用時の自動保存は統合 watcher `watch-all` で行う
- 親 workspace の `.opencode/agents/` や custom command に開始時参照ルールをまとめるのがおすすめ

```bash
# 既存の OpenCode session を一括取り込み
uv run kasane import-opencode

# 常駐監視では Claude Code / Codex / OpenCode を 1 プロセスでまとめて監視する
uv run kasane watch-all --interval 30
```

#### 常駐 watcher のおすすめ運用

- 初回セットアップ時だけ `import-claude` / `import-codex` / `import-opencode` を流して過去履歴を取り込む
- 以後は `watch-all` を常駐させて、新しい更新だけを軽く追う
- `watch-all` は初回起動時に現在位置を seed するため、未取り込みの古い履歴まで自動で掘り返さない
- 更新中の session は一定時間 settle するまで保留するため、進行中の長い会話を毎回再埋め込みしない
- Claude Code / Codex / OpenCode は同一プロセスで監視するので、埋め込みモデルのメモリ常駐も 1 本で済む

#### systemd ユーザーユニットによる常駐

`systemd/kasane-watch.service` を `~/.config/systemd/user/` に配置して有効化する。
Claude Code / Codex / OpenCode の 3 エージェントをまとめて監視する。

```bash
# 旧ユニット（kasane-codex-watch.service）からの移行手順
systemctl --user disable kasane-codex-watch.service
systemctl --user stop kasane-codex-watch.service
cp systemd/kasane-watch.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now kasane-watch.service
```

### 補助コマンド

- 状態確認には `stats` を使う
- DB メンテナンスには `optimize` を使う

### 統計情報

```bash
uv run kasane stats
```

### データベース最適化

```bash
uv run kasane optimize
```

### DB path

kasane の DB path は以下の優先順位で決まる。

1. `KASANE_DB_PATH` が設定されていれば、その値を使う
2. 未設定時はリポジトリ内の `data/memory.db` を使う

付属の systemd watcher は `KASANE_DB_PATH=/home/karaki/dev/data/memory.db` を指定している。
CLI でも同じ DB を使う場合は、この環境変数を設定する。
この repository の systemd unit を user service に反映するには、手動で unit を
install し、必要に応じて `systemctl --user daemon-reload` と service restart を行う。
この作業は自動では行わない。

## ウォームサーチ（search コマンドの高速化）

`search` コマンドは初回起動時に埋め込みモデル（~1.9GB）をロードするため約 7.5 秒かかる。
`watch-all`（または `watch-claude` / `watch-codex` / `watch-opencode`）が常駐している場合は、
モデルがすでにメモリ上に展開されており、検索を Unix ドメインソケット越しに委譲することでサブ秒で応答する。

### ソケットパス

| 設定方法 | パス |
|----------|------|
| デフォルト | `<DB ファイルと同じディレクトリ>/kasane-search.sock` |
| 環境変数で上書き | `KASANE_SEARCH_SOCKET=/path/to/kasane-search.sock` |

### 動作

- `search` コマンドはまずソケットへの接続を試みる
- watcher が起動していればウォームパス（ソケット経由）で即時応答する
- watcher が起動していなければフォールバックとしてインプロセス検索を行う（従来どおり ~7.5 秒）
- フォールバックは自動で行われるため、ユーザーの操作は不要

### セキュリティ

ソケットファイルのパーミッションは `0o600`（所有者のみ読み書き可能）に設定される。

## アーキテクチャ

- **埋め込み**: Ruri v3-310M（日本語特化、ローカル実行）
- **データベース**: SQLite（FTS5 + sqlite-vec、WAL モード）
- **検索**: キーワード検索 + ベクトル検索のハイブリッド（RRF統合）
- **時間減衰**: 30日半減期
- **ウォームサーチ**: watcher daemon がソケットサーバーを常駐、search コマンドが委譲

## 注意事項

- `memory.db` は個人データを含むため、場所に関係なく git に commit しない
- 監査スクリプトの既定の DB は repo 外の `../data/memory.db`
- 外部 API（OpenAI Embeddings 等）は使用しない
- LLM による要約は行わない
