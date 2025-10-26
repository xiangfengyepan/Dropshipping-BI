import time
from data_extraction import *

def main():
    print("🚀 Welcome to the Alibaba RL Data Extraction Project!")
    
    # Path to your dataset file
    dataset_file = "../dataset/alibaba_dataset.csv"  # change to your dataset path
    
    # Load the data with timing
    start_time = time.time()
    try:
        df = load_dataset(dataset_file, chunksize=1000, chunk_to_extract=100)
        end_time = time.time()
        print(f"✅ Data loaded successfully in {end_time - start_time:.2f} seconds!")
    except FileNotFoundError:
        print(f"❌ Dataset file not found: {dataset_file}")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        
    print("Here are summary of the dataset:")
    
    describe_dataset_ranges(df)
    describe_dataset_detailed(df)
    user_behavior_insights(df)
    analyze_user_activity(df)

    
if __name__ == "__main__":
    main()
