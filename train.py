import os

from autotrain.params import TextClassificationParams
from autotrain.project import AutoTrainProject
from dotenv import load_dotenv

load_dotenv()

params = TextClassificationParams(
    model=os.getenv("TRAIN_BASE_MODEL"),
    project_name=os.getenv("TRAIN_PROJECT_NAME"),
    log="tensorboard",
    # data
    data_path="./dataset/train",
    train_split="train",
    valid_split="test",
    text_column="text",
    target_column="label",
    # params
    lr=1e-5,
    epochs=1,
    max_seq_length=512,
    batch_size=8,
    # hub
    token=os.getenv("HF_TOKEN"),
    username=os.getenv("HF_USERNAME"),
    push_to_hub=True,
)

project = AutoTrainProject(params=params, backend="local", process=True)

project.create()

os.system("shutdown now")
