from roboflow import Roboflow

rf = Roboflow(api_key="o9uA4UBxQ8SXFp0ezAWU")

project = rf.workspace("middle-east-tech-university").project("fire-and-smoke-detection-hiwia")
version = project.version(2)

dataset = version.download("yolov8")

print("Dataset downloaded to:", dataset.location)