import time
import data_load_node as dl
import data_analysis_node as da
import agent_node as agent

def main():    
    # Path to your dataset file
    ALIBABA_DATASET_PATH = "../dataset/alibaba_dataset.csv"  

    # Load the data with timing
    start_time = time.time()
    try:
        df = dl.load_alibaba_dataset(ALIBABA_DATASET_PATH, chunksize=1000, chunk_to_extract=1000)
        end_time = time.time()
        print(f"Data loaded successfully in {end_time - start_time:.2f} seconds!")
    except FileNotFoundError:
        print(f"Dataset file not found: {ALIBABA_DATASET_PATH}")
    except Exception as e:
        print(f"Error loading data: {e}")
        
    # describe_dataset_ranges(df)
    # describe_dataset_detailed(df)
    # analyze_user_activity(df)
    # analyze_hourly_activity(df)
    summary = da.summarize_findings(df,output_path="summary_report.txt")


    print("Alibaba BI Agent started with Gemini API")
    answer = agent.bi_agent(summary, "Which pages have the highest average predicted CTR ()?")
    print(answer)

    
if __name__ == "__main__":
    main()
