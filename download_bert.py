from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="google-bert/bert-base-chinese",
    local_dir="./bert_local",
    local_dir_use_symlinks=False,
    endpoint="https://hf-mirror.com"
)
