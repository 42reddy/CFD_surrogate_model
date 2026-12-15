import torch
from FNO import  FNO_network
from load_flowbench import train_loader, val_loader, test_X, test_Y
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


model = FNO_network(3, 3, modes=16, width=32, n_blocks=4).to(device)

n_epochs = 100

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
loss_fn = torch.nn.MSELoss()


for epoch in range(n_epochs):
    model.train()
    train_loss = 0.0

    train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1} [Train]", leave=False)
    for xb, yb in train_bar:
        xb = xb.to(device)
        yb = yb.to(device)

        pred = model(xb)
        loss = loss_fn(pred, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        train_bar.set_postfix(loss=loss.item())

    scheduler.step()

    model.eval()
    val_loss = 0.0
    val_bar = tqdm(val_loader, desc=f"Epoch {epoch + 1} [Val]", leave=False)
    with torch.no_grad():
        for xb, yb in val_bar:
            xb = xb.to(device)
            yb = yb.to(device)

            pred = model(xb)
            loss = loss_fn(pred, yb)
            val_loss += loss.item()
            val_bar.set_postfix(loss=loss.item())

    print(f"Epoch {epoch + 1}: Train Loss = {train_loss / len(train_loader):.3e}, Val Loss = {val_loss / len(val_loader):.3e}")

    torch.save(model.state_dict(), "fno_flowbench.pth")


# relative L2 error on the unseen shapes
model.eval()
with torch.no_grad():
    pred = torch.cat([model(xb.to(device)).cpu() for xb in test_X.split(16)])

for i, name in enumerate(["u", "v", "p"]):
    err = torch.norm(pred[:, i] - test_Y[:, i]) / torch.norm(test_Y[:, i])
    print(f"Relative L2 Error in {name}: {err.item():.4f}")
