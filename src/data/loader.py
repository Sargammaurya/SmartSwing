from torch.utils.data import DataLoader
from smartSwing.src.data.dataset import GolfDBDataset

def get_loader(data_dir, csv_file, batch_size=1, seq_len=None, shuffle=True, num_workers=0):
    dataset = GolfDBDataset(data_dir, csv_file, seq_len=seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return loader
