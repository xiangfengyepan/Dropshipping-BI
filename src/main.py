from workflow_builder import run_workflow

def main():
    ALIBABA_DATASET_PATH = "../dataset/alibaba_dataset.csv"
    question = "Which pages have the highest average predicted CTR?"
    run_workflow(ALIBABA_DATASET_PATH, question)

if __name__ == "__main__":
    main()
