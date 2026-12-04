# 项目存储 watchdog

北京集群使用 `/ML-vePFS/novel_rd/jesse`，开发节点使用 `/manifoldai-infra-infra/jesse`。两端使用同一项目相对路径。例如 `dataset/libero_90/<demo>.hdf5` 对应 `tos://manifold-obs/novel_rd/jesse/dataset/libero_90/<demo>.hdf5`。两端也可以通过 `TEAM_ROOT` 和 `TOS_TEAM_ROOT` 指定挂载根。

- 归档每小时运行。读取已稳定 24 小时的 `dataset/`、`ckpt/` 和已登记的入选权重目录。LIBERO-Plus 资产使用原始 `assets.zip` 归档，可从该压缩包重建已解压的资产树。每轮最多上传 32 GiB，执行超过 40 分钟时停止发起新传输。上传启用 ToS 自带校验，随后检查对象长度和 SHA-256 元数据。已有对象内容不一致时记录冲突。
- 清理按 `storage.json` 中 `evictions` 的精确文件登记来执行。每条填写 `path`、`sha256`、`jobs`（依赖该文件的 MLP 作业 ID）和 `reason`。登记前确认没有正在使用或待恢复的消费者。清理时核实这些作业已结束、原文件稳定、ToS 对象可读并且两端 SHA-256 匹配。
- 已清理的文件通过 `restore` 恢复到相同相对路径，恢复完成后才发布当地文件。已经存在且内容相同的文件可直接复用。文件正在运行或仍用于复现时，保留 vePFS 副本。
- 可重建的缓存、滚动 checkpoint 等任务内部临时文件，由完成作业在产物校验通过后清理。日志、数据划分和评估指标留档。

```bash
bash code/watchdog/deepclean.sh                # 查看本轮候选
bash code/watchdog/deepclean.sh --apply        # 执行本轮归档及已登记的清理
python3 code/watchdog/storage_watchdog.py restore ckpt/example/weights.safetensors
```

项目根目录下 `.storage_watchdog/` 保存并发锁、传输续传记录、校验目录和 `status.json`。其中 `released_bytes` 记录本轮释放的 vePFS 空间。Cron 配置由运行该 watchdog 的节点持有，脚本和配置随项目共享。

节点重建后可用 `bash code/watchdog/install_cron.sh` 恢复本节点调度。每小时第 17 分钟执行，重叠作业通过共享锁跳过。
