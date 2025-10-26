import time
from data_extraction_node import *
from langgraph_bi_agent_node import bi_agent

def main():    
    # Path to your dataset file
    DATASET_PATH = "../dataset/alibaba_dataset.csv"  

    # Load the data with timing
    start_time = time.time()
    try:
        df = load_dataset(DATASET_PATH, chunksize=1000, chunk_to_extract=100)
        end_time = time.time()
        print(f"✅ Data loaded successfully in {end_time - start_time:.2f} seconds!")
    except FileNotFoundError:
        print(f"❌ Dataset file not found: {DATASET_PATH}")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        
    print("Here are summary of the dataset:")
    
    describe_dataset_ranges(df)
    describe_dataset_detailed(df)

    print("🚀 Alibaba BI Agent started with Gemini API")

    df = load_dataset(DATASET_PATH, chunk_to_extract=5)
    processed_df = feature_engineering_node(df)
    answer = bi_agent(processed_df, "Which pages have the highest average predicted CTR?")

    print(answer)
    print("\n💡 BI Agent Answer:")
    print(answer)

    
if __name__ == "__main__":
    main()
