# 首先安装工具：pip install huggingface_hub
from huggingface_hub import snapshot_download

# 指定模型名称
model_id = "Qwen/Qwen2-0.5B-Instruct"

# 下载到当前目录下的 qwen_local 文件夹
snapshot_download(
    repo_id=model_id,
    local_dir="./qwen_local",
    local_dir_use_symlinks=False, # 建议设为 False，方便拷贝
    ignore_patterns=["*.msgpack", "*.h5"] # 只需要权重文件，可以忽略其他框架的格式
)
print("下载完成！请将 qwen_local 文件夹上传至服务器。")