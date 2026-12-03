import os

import torch
from torch_geometric import data as DATA
from torch_geometric.data import InMemoryDataset


class MultitaskDataset(InMemoryDataset):
    """Generic DTA/DTI graph dataset."""

    def __init__(
        self,
        root,
        dataset,
        xd=None,
        xt=None,
        y=None,
        transform=None,
        pre_transform=None,
        smile_graph=None,
    ):
        self.dataset = dataset
        # PyG calls process() without arguments from super().__init__ when the
        # processed file does not exist, so retain preprocessing inputs here.
        self.xd = xd
        self.xt = xt
        self.y = y
        self.smile_graph = smile_graph
        super().__init__(root, transform, pre_transform)
        print(f"Loading processed data: {self.processed_paths[0]}")
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return [self.dataset + ".pt"]

    def download(self):
        pass

    def process(self):
        xd = self.xd
        xt = self.xt
        y = self.y
        smile_graph = self.smile_graph
        if any(value is None for value in (xd, xt, y, smile_graph)):
            raise FileNotFoundError(
                f"Processed dataset not found: {self.processed_paths[0]}. "
                "Generate it first with create_multitask_data.py."
            )
        if not (len(xd) == len(xt) == len(y)):
            raise ValueError("Drug, protein, and label sample counts must match")

        data_list = []
        for index, (smiles, target, labels) in enumerate(zip(xd, xt, y), start=1):
            c_size, features, edge_index, edge_attr = smile_graph[smiles]
            graph_data = DATA.Data(
                x=torch.as_tensor(features, dtype=torch.float32),
                edge_index=torch.as_tensor(
                    edge_index, dtype=torch.long
                ).t().contiguous(),
                edge_attr=torch.as_tensor(edge_attr, dtype=torch.float32),
                y=torch.as_tensor(labels, dtype=torch.float32).reshape(1, -1),
            )
            graph_data.target = torch.as_tensor([target], dtype=torch.long)
            graph_data.c_size = torch.as_tensor([c_size], dtype=torch.long)
            graph_data.smiles = smiles
            data_list.append(graph_data)

            if index % 1000 == 0 or index == len(xd):
                print(f"Building graph samples: {index}/{len(xd)}")

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
