# kasane — Claude Code / Codex / OpenCode / agy 向け長期記憶システム

Claude Code / Codex / OpenCode / agy のセッション間で会話の記憶を永続化するシステム。

## Quick Start

Linux（WSL を含む）で動く。[uv](https://docs.astral.sh/uv/) が必要。常駐には systemd のユーザーユニットを使う。

```bash
git clone https://github.com/arkB/kasane.git
cd kasane

# 依存パッケージをインストール
uv sync

# 初回セットアップ（モデルDL・DB初期化・systemd 常駐化・MCP 設定出力を一括実行）
uv run kasane setup

# 既存履歴もまとめて取り込む場合（履歴が多いと時間がかかる）
uv run kasane setup --import-history

# Claude Code に記憶を自動で渡す hook を登録する（~/.claude/settings.json の写しを取ってから書き換える）
uv run kasane install-hooks

# 保存済みメモリの状態を確認
uv run kasane stats

# 過去の会話を検索
uv run kasane search --query "Tailscale 設定"
```

`kasane setup` は現在の仮想環境パスを使って systemd ユーザーユニットを自動生成・有効化し、各エージェントに貼り付ける MCP 設定 JSON と指示文スニペットを出力します（`--dry-run` / `--no-systemd` / `--skip-warmup` も指定可能）。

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

# watcher で意味検索も行う
uv run kasane search --vector --query "以前のネットワーク構成"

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

watcher を常駐させない場合は、`~/.claude/settings.json` の `Stop` hook に `bash /path/to/kasane/scripts/claude_stop_hook.sh` を登録しても保存できる。
スクリプトは保存を切り離したプロセスに任せてすぐ戻り、結果と失敗を `data/hook.log` に残す。`jq`、`flock`、`setsid` を使う。

#### Codex

- 既存の履歴は `import-codex` で一括取り込みする
- 常用時の自動保存は統合 watcher `watch-all` で行う
- Codex が操作の承認を判定するために内部で起こす会話（`thread_source: guardian_review`）は取り込まない。元の会話の履歴を丸ごと貼った判定用のやりとりで、元の会話と中身が重なるため。以前の版で取り込んだ分は `kasane rebuild --apply` で消える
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
- Claude Code / Codex / OpenCode は同じ watcher で監視し、推論用プロセスを共有する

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

### 検索範囲と前後の会話

```bash
kasane search --query "認証 設定" --project kasane --since 90d
kasane search --query "デプロイ" --source codex --since 2026-01-01 --vector
kasane context 123 --before 2 --after 3
```

- 検索結果の `id` はチャンクの番号。`context` は同じセッション内の前後を保存順に表示する。
- `--project` は記録された作業ディレクトリの末尾名か絶対パスと一致するものを選ぶ。古い記憶で作業ディレクトリが不明な場合は対象外になる。
- `--source` は `claude`、`codex`、`opencode`、`agy` のいずれか。`--since` はセッションの作成日時を基準にする。
- 空白区切りの複数語はどれかに一致したものから、一致語の多い候補を優先する。1〜2文字の語は本文も走査する。本文が完全に同じ候補は1件だけ表示する。
- MCP は `uv run python -m kasane.mcp_server` で起動する。標準入出力で1行ごとにJSON-RPCを送受信する。`search_memories`（`project`、`source`、`since` 対応）・`get_memory_context`（前後チャンク取得）・`memory_stats` を提供する。
- Claude Code の hook に `kasane hook-context` を登録すると、関連する記憶を自動で差し込める。`kasane install-hooks` が `~/.claude/settings.json` に登録する（既存の hooks は残し、元のファイルの写しを作る。`--dry-run` で書き込まずに確認）。

### 自動注入（hook）

- **会話を始めたとき**（`SessionStart` の startup / clear）: 同じ作業ディレクトリの直近2セッションについて、日付と最初・最後の依頼を差し込む。あわせて watcher にモデルの読み込みを始めさせる。
- **プロンプトを送ったとき**（`UserPromptSubmit`）: 関連する記憶を最大3件差し込む。全文検索にはプロンプトから抜き出した語（ひらがなと記号で区切った、2文字以上の漢字・カタカナ・英数字）を、ベクトル検索にはプロンプト全体を使う。ベクトル検索は watcher がモデルを読み込んでいるときだけ使い、そうでなければ全文検索だけで返す。
- いま話している会話自身は差し込まない。一番よく合う記憶をその会話ですでに差し込んでいれば、同じ話題の続きとみなして何も足さない。差し込んだ記憶の番号は `~/.cache/kasane/hook/` に会話ごとに残し、7日たったら消す。
- 点数が `--min-score`（既定 0.025）に届かない記憶は差し込まない。全体で `--max-chars`（既定 2500 文字）に収め、1件あたりの長さは均等に割り当てる。`--no-vector` で全文検索だけにする。

### セッションの管理

```bash
kasane pin SESSION_ID
kasane unpin SESSION_ID
kasane forget SESSION_ID --yes
```

検索結果の `session` の値を指定する。`pin` は検索候補に入ったセッションのスコアを1.5倍にする。
`forget` はそのセッションをDBと検索インデックスから削除し、同じIDの再取り込みを抑止する。
元の会話ファイルと既存バックアップには内容が残る。削除前のバックアップを復元すると再取り込みの抑止も戻る。

### 診断と再構築

```bash
kasane doctor
kasane doctor --coverage
kasane rebuild --source codex
kasane rebuild --source codex --apply
```

`doctor` はSQLite、全文インデックス、ベクトルIDの対応を検査する。`parser_v2_sessions` は新しいパーサーで保存されたセッション数。
`--coverage` は更新時刻が一致するCodex履歴の最終回答を保存済みの回答本文と照合し、未確認の件数を出す。欠落を検出すると終了コード1を返す。

`rebuild` は既存DBが記録している履歴の読み直しを試す。既定はプレビュー。Codex の承認判定の会話は読み直さずに消す（プレビューでは `excluded` に件数だけ出す）。
`--apply` では先にバックアップを作り、更新時刻が同じ履歴も解析する。本文が一致するベクトルは再利用し、新規分の計算が終わったセッションから反映する。
元ファイルがない、会話を抽出できない、IDが一致しない場合は既存データを保持する。未登録の過去履歴には `import-*` を使う。
再構築はCPUとメモリを使う。途中で停止した場合は同じコマンドを再実行できる。

```bash
kasane reembed
kasane reembed --apply
```

`reembed` は保存済みの記憶を Ruri v3-130M とモデルカードどおりの prefix（`検索クエリ: ` / `検索文書: `）でベクトル化し直す。
初期の kasane は Ruri v3-310M に `query: ` / `passage: ` を付けていたため、そのころから使っている DB が対象になる。既定はプレビュー。
`--apply` では先にバックアップを作り、新しいベクトルを別の表に作ってから、全件そろった時点で差し替えて DB の方式を切り替える。
切り替えまでは検索も保存も旧方式のまま動く。途中で止めた場合は同じコマンドで続きから再開できる。
新しく作った DB は最初から新しい方式を使う。

### バックアップと復元

```bash
kasane backup
kasane backup --output /path/to/new-backup.db
kasane restore /path/to/backup.db --yes
```

手動バックアップは既定でDBの隣の `backups/` に作成する。既存ファイルは上書きしない。
復元前にwatcher、再構築などの書き込み処理を停止する。復元時も現在のDBのバックアップを作成する。復元後に `kasane doctor` で検査し、watcherを起動する。

付属のユーザーユニットは `~/dev/kasane` の仮想環境を使用する。日次バックアップは専用ディレクトリで直近7回分を保持する。手動バックアップは自動削除しない。

```bash
install -Dm644 -t ~/.config/systemd/user systemd/kasane-backup.{service,timer} systemd/kasane-rebuild.service
systemctl --user daemon-reload
systemctl --user enable --now kasane-backup.timer
# 任意で全ソースの再構築と最終回答の照合を1回実行
systemctl --user start --no-block kasane-rebuild.service
journalctl --user -u kasane-rebuild.service -n 10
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
2. `~/.config/kasane/db-path` に絶対パスを1行で記載すると、CLI、MCP、watcher で共有できる
3. 両方とも未設定なら、ソースチェックアウトでは `data/memory.db` を使う

以前の systemd unit で DB を指定していた場合、**unit の更新前に**既存の DB パスを
上記の設定ファイルに保存する。DB 自体の移動や再作成は不要。設定変更後は watcher を再起動する。
環境変数でパスを上書きする場合は、各プロセスに同じ値を渡す。

## 検索と取り込み

- CLI と MCP の既定はローカルの全文検索。従来の `--no-vector` も使える。
- `search --vector` または MCP の `use_vector: true` で常駐 watcher にハイブリッド検索を依頼する。
  watcher が停止中、モデルが取り込み中、またはソケットの応答待ちが 0.7 秒を超えた場合は全文検索を使う。
  検索クライアントはモデルをロードしない。
- watcher は最初の意味検索か取り込み時に推論プロセスを起動し、最後の推論から120秒後に解放する。
  モデルが解放されている間の意味検索は、裏でモデルの読み込みを始めてすぐ全文検索の結果を返す。
  読み込みが終わると（数秒）、以降の `--vector` 検索はベクトル検索を併用する。
- watcher 側の `KASANE_MODEL_IDLE_SECONDS` で待機秒数を変更できる。0 で起動時からモデルを常駐させる。
  不正な値の場合は警告を出して120秒を使う。
  systemd ではサービスの環境変数を変更後に watcher を再起動する。履歴再構築は別プロセスで実行し、完了時にメモリを解放する。
- ソケットは DB と同じディレクトリに置く。`memory.db` では `kasane-search.sock`、
  その他の DB では `<ファイル名>.sock` を使う。`KASANE_SEARCH_SOCKET` で上書きできる。
- watcher は更新から120秒経過したセッションを古い順に取り込む。監視時の件数上限は
  1回の処理で取り込む件数に適用する。手動の `import-*` は従来どおり最新 N 件を対象とする。
- 取り込みに失敗したセッションは次の周期で再試行し、それより新しい取り込み位置へは進まない。
  同じ更新時刻のまま3回失敗したセッションは、次に更新されるまで再試行しない。
- 更新時は同じセッション内で本文が一致するベクトルを再利用する。新規分の推論が成功してから、
  本文・メタデータ・検索インデックスをまとめて更新する。
- 推論の既定バッチサイズは2件。1,024文字を超えるチャンクは1件ずつ処理する。`KASANE_BATCH_SIZE` で変更できる。
  `OMP_NUM_THREADS` と `MKL_NUM_THREADS` は未設定時に2を使う。

### セキュリティ

ソケットファイルのパーミッションは `0o600`（所有者のみ読み書き可能）に設定される。

## アーキテクチャ

- **埋め込み**: Ruri v3-130M（日本語特化、ローカル実行）
- **データベース**: SQLite（FTS5 + sqlite-vec、WAL モード）
- **検索**: 全文検索、任意でベクトル検索を併用
- **時間減衰**: 30日ごとに新しさの加点を半減し、元スコアの80%以上を保持
- **ウォームサーチ**: watcher daemon がソケットサーバーを常駐、search コマンドが委譲

## 注意事項

- `memory.db` は個人データを含むため、場所に関係なく git に commit しない
- 監査スクリプトもCLIと同じDB設定を参照する
- 外部 API（OpenAI Embeddings 等）は使用しない
- LLM による要約は行わない
