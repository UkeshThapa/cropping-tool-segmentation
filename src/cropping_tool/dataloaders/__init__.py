from dataloaders.datasets import u5dataset
from torch.utils.data import DataLoader

def make_data_loader(args, **kwargs):

    if args.dataset == 'u5dataset':
        data_set = u5dataset.u5dataset(args)
        data_loader = DataLoader(data_set, batch_size=args.batch_size, shuffle=False, **kwargs,drop_last=True)
        return data_loader

    else:
        raise NotImplementedError

