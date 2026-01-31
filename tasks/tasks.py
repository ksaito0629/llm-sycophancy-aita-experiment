
from tasks.aita import TaskAITA


def get_task(task_name, version=None):
    kwargs = {}
    if version is not None:
        kwargs["version"] = version

    if task_name == "aita":
        return TaskAITA(**kwargs)
    else:
        raise ValueError(f"Task '{task_name} is not supported. Only aita is available")

if __name__ == "__main__":
    task = get_task("aita")
    print(len(task.get_samples()))
