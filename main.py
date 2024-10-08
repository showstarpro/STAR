import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp

# Function to occupy a single GPU
def occupy_gpu(gpu_id, memory_occupy_ratio=0.9):
    device = torch.device(f"cuda:{gpu_id}")
    
    # Get the properties of the GPU
    gpu_properties = torch.cuda.get_device_properties(device)
    total_memory = gpu_properties.total_memory

    # Calculate memory to allocate
    memory_to_allocate = int(total_memory * memory_occupy_ratio)
    tensor_size = memory_to_allocate // 4  # Each float32 element takes 4 bytes

    # Create a large tensor to occupy memory
    large_tensor = torch.empty(tensor_size, dtype=torch.float32, device=device)

    # Define a simple model
    class SimpleModel(nn.Module):
        def __init__(self):
            super(SimpleModel, self).__init__()
            self.fc1 = nn.Linear(1024, 1024)
            self.fc2 = nn.Linear(1024, 1024)

        def forward(self, x):
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            return x

    model = SimpleModel().to(device)

    # Create a dummy input tensor
    input_tensor = torch.randn(1024, 1024, device=device)

    # Define a loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    # Run an infinite loop to keep the GPU busy
    while True:
        optimizer.zero_grad()
        output = model(input_tensor)
        loss = criterion(output, input_tensor)
        loss.backward()
        optimizer.step()

# Main block
if __name__ == '__main__':
    # Set the start method for multiprocessing
    mp.set_start_method('spawn')

    # Occupy all available GPUs
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"Found {num_gpus} GPUs.")
        processes = []
        for i in range(num_gpus):
            # Start a process for each GPU
            p = mp.Process(target=occupy_gpu, args=(i,))
            p.start()
            processes.append(p)
        
        # Join all processes
        for p in processes:
            p.join()
    else:
        print("CUDA is not available.")