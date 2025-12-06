import time
import os
from smartSwing.src.data.loader import get_loader

def test_data_loading():
    data_dir = '/nuvodata/User_data/sahil/work/golf/videos_160'
    csv_file = '/nuvodata/User_data/sahil/work/golf/GolfDB.csv'
    
    print("Initializing DataLoader...", flush=True)
    loader = get_loader(data_dir, csv_file, batch_size=1, shuffle=False)
    
    print("Loading one batch...", flush=True)
    start_time = time.time()
    for i, batch in enumerate(loader):
        landmarks = batch['landmarks']
        labels = batch['labels']
        print(f"Batch {i}: Landmarks shape: {landmarks.shape}, Labels shape: {labels.shape}")
        
        # Just test one batch for speed
        if i == 0:
            break
            
    end_time = time.time()
    print(f"Time taken for one video: {end_time - start_time:.2f} seconds")

if __name__ == "__main__":
    test_data_loading()
