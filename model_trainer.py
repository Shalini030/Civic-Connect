import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import pickle

class MunicipalComplaintDataset(Dataset):
    """Custom Dataset for Municipal Complaint Images"""
    
    def __init__(self, image_paths, departments, issue_types, transform=None):
        self.image_paths = image_paths
        self.departments = departments
        self.issue_types = issue_types
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        try:
            image_path = self.image_paths[idx]
            image = Image.open(image_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
            
            department = self.departments[idx]
            issue_type = self.issue_types[idx]
            
            return image, department, issue_type
        except Exception as e:
            print(f"Error loading image {self.image_paths[idx]}: {e}")
            # Return a black dummy image to avoid crashing
            if self.transform:
                dummy_image = torch.zeros(3, 224, 224)
            else:
                dummy_image = Image.new('RGB', (224, 224), (0, 0, 0))
                if self.transform:
                    dummy_image = self.transform(dummy_image)
            return dummy_image, self.departments[idx], self.issue_types[idx]

class MunicipalComplaintClassifier(nn.Module):
    """Municipal Complaint Classifier - Works offline without pre-trained weights"""
    
    def __init__(self, num_departments, num_issue_types, dropout_rate=0.5):
        super(MunicipalComplaintClassifier, self).__init__()
        
        # Try to load pre-trained ResNet-50, fallback to non-pretrained if network fails
        try:
            print("Attempting to load pre-trained ResNet-50...")
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            print("✅ Pre-trained ResNet-50 loaded successfully!")
        except Exception as e:
            print(f"⚠️  Could not load pre-trained weights: {e}")
            print("🔄 Loading ResNet-50 without pre-trained weights...")
            self.backbone = models.resnet50(weights=None)  # No pre-trained weights
            print("✅ ResNet-50 architecture loaded (training from scratch)")
        
        # Remove the final classification layer
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Feature dimension from ResNet-50
        feature_dim = 2048
        
        # Shared feature layers
        self.shared_fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 1024),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(1024),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512)
        )
        
        # Department classification head
        self.department_classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Linear(256, num_departments)
        )
        
        # Issue type classification head
        self.issue_type_classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Linear(256, num_issue_types)
        )
        
        # Initialize weights properly for non-pretrained model
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Xavier/Kaiming initialization"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Extract features using ResNet-50 backbone
        features = self.backbone(x)
        features = features.view(features.size(0), -1)  # Flatten
        
        # Shared feature processing
        shared_features = self.shared_fc(features)
        
        # Classification heads
        department_output = self.department_classifier(shared_features)
        issue_type_output = self.issue_type_classifier(shared_features)
        
        return department_output, issue_type_output

def load_dataset(dataset_path):
    """Load and organize dataset from folder structure"""
    print(f"📁 Loading dataset from: {os.path.abspath(dataset_path)}")
    
    image_paths = []
    departments = []
    issue_types = []
    
    # Walk through the dataset directory
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                image_path = os.path.join(root, file)
                
                # Extract department and issue type from path
                path_parts = os.path.normpath(root).split(os.sep)
                
                # Find department (should be after 'Dataset')
                try:
                    dataset_idx = None
                    for i, part in enumerate(path_parts):
                        if 'dataset' in part.lower():
                            dataset_idx = i
                            break
                    
                    if dataset_idx is not None and len(path_parts) > dataset_idx + 1:
                        department = path_parts[dataset_idx + 1]
                        
                        # Issue type is the last directory in path
                        if len(path_parts) > dataset_idx + 2:
                            issue_type = path_parts[-1]
                        else:
                            issue_type = "General"
                        
                        image_paths.append(image_path)
                        departments.append(department)
                        issue_types.append(issue_type)
                except (ValueError, IndexError):
                    continue
    
    print(f"📊 Dataset loaded:")
    print(f"  Total images: {len(image_paths)}")
    print(f"  Departments: {sorted(set(departments))}")
    print(f"  Issue types: {sorted(set(issue_types))}")
    
    return image_paths, departments, issue_types

def get_transforms():
    """Define data transformations"""
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def train_model(model, train_loader, val_loader, num_epochs=30, device='cuda'):
    """Training function with improved training strategy"""
    
    # Loss functions with class weighting for imbalanced data
    dept_criterion = nn.CrossEntropyLoss()
    issue_criterion = nn.CrossEntropyLoss()
    
    # Optimizer with different learning rates
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=3e-4, 
        epochs=num_epochs, 
        steps_per_epoch=len(train_loader),
        pct_start=0.3
    )
    
    # Training history
    history = {
        'train_dept_loss': [], 'train_issue_loss': [], 'train_total_loss': [],
        'val_dept_loss': [], 'val_issue_loss': [], 'val_total_loss': [],
        'val_dept_acc': [], 'val_issue_acc': []
    }
    
    best_val_acc = 0.0
    patience = 10
    patience_counter = 0
    
    print(f"🏋️  Starting training for {num_epochs} epochs...")
    print("=" * 60)
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_dept_loss = 0.0
        train_issue_loss = 0.0
        
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]', leave=False)
        for images, dept_labels, issue_labels in train_bar:
            images = images.to(device)
            dept_labels = torch.tensor(dept_labels, dtype=torch.long).to(device)
            issue_labels = torch.tensor(issue_labels, dtype=torch.long).to(device)
            
            optimizer.zero_grad()
            
            dept_outputs, issue_outputs = model(images)
            
            dept_loss = dept_criterion(dept_outputs, dept_labels)
            issue_loss = issue_criterion(issue_outputs, issue_labels)
            
            # Combined loss with equal weighting
            total_loss = dept_loss + issue_loss
            
            total_loss.backward()
            
            # Gradient clipping to prevent explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            train_dept_loss += dept_loss.item()
            train_issue_loss += issue_loss.item()
            
            train_bar.set_postfix({
                'dept_loss': f'{dept_loss.item():.3f}',
                'issue_loss': f'{issue_loss.item():.3f}',
                'lr': f'{scheduler.get_last_lr()[0]:.6f}'
            })
        
        # Validation phase
        model.eval()
        val_dept_loss = 0.0
        val_issue_loss = 0.0
        dept_correct = 0
        issue_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]', leave=False)
            for images, dept_labels, issue_labels in val_bar:
                images = images.to(device)
                dept_labels = torch.tensor(dept_labels, dtype=torch.long).to(device)
                issue_labels = torch.tensor(issue_labels, dtype=torch.long).to(device)
                
                dept_outputs, issue_outputs = model(images)
                
                dept_loss = dept_criterion(dept_outputs, dept_labels)
                issue_loss = issue_criterion(issue_outputs, issue_labels)
                
                val_dept_loss += dept_loss.item()
                val_issue_loss += issue_loss.item()
                
                # Calculate accuracy
                _, dept_pred = torch.max(dept_outputs, 1)
                _, issue_pred = torch.max(issue_outputs, 1)
                
                dept_correct += (dept_pred == dept_labels).sum().item()
                issue_correct += (issue_pred == issue_labels).sum().item()
                total_samples += dept_labels.size(0)
        
        # Calculate averages
        avg_train_dept_loss = train_dept_loss / len(train_loader)
        avg_train_issue_loss = train_issue_loss / len(train_loader)
        avg_val_dept_loss = val_dept_loss / len(val_loader)
        avg_val_issue_loss = val_issue_loss / len(val_loader)
        
        dept_accuracy = 100 * dept_correct / total_samples
        issue_accuracy = 100 * issue_correct / total_samples
        avg_accuracy = (dept_accuracy + issue_accuracy) / 2
        
        avg_val_total_loss = avg_val_dept_loss + avg_val_issue_loss
        
        # Update history
        history['train_dept_loss'].append(avg_train_dept_loss)
        history['train_issue_loss'].append(avg_train_issue_loss)
        history['train_total_loss'].append(avg_train_dept_loss + avg_train_issue_loss)
        history['val_dept_loss'].append(avg_val_dept_loss)
        history['val_issue_loss'].append(avg_val_issue_loss)
        history['val_total_loss'].append(avg_val_total_loss)
        history['val_dept_acc'].append(dept_accuracy)
        history['val_issue_acc'].append(issue_accuracy)
        
        print(f'\nEpoch {epoch+1}/{num_epochs}:')
        print(f'Train Loss - Dept: {avg_train_dept_loss:.4f}, Issue: {avg_train_issue_loss:.4f}')
        print(f'Val Loss - Dept: {avg_val_dept_loss:.4f}, Issue: {avg_val_issue_loss:.4f}')
        print(f'Val Accuracy - Dept: {dept_accuracy:.2f}%, Issue: {issue_accuracy:.2f}%')
        print(f'Learning Rate: {scheduler.get_last_lr()[0]:.6f}')
        
        # Early stopping and model saving
        if avg_accuracy > best_val_acc:
            best_val_acc = avg_accuracy
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'history': history
            }, 'best_municipal_classifier.pth')
            print(f'✅ New best model saved! Avg Accuracy: {avg_accuracy:.2f}%')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stopping triggered after {patience} epochs without improvement')
                break
        
        print('-' * 60)
    
    return history

def plot_training_history(history):
    """Plot training history"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(history['train_dept_loss']) + 1)
    
    # Department loss
    ax1.plot(epochs, history['train_dept_loss'], 'b-', label='Train Dept Loss', alpha=0.7)
    ax1.plot(epochs, history['val_dept_loss'], 'r-', label='Val Dept Loss', alpha=0.7)
    ax1.set_title('Department Classification Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Issue type loss
    ax2.plot(epochs, history['train_issue_loss'], 'b-', label='Train Issue Loss', alpha=0.7)
    ax2.plot(epochs, history['val_issue_loss'], 'r-', label='Val Issue Loss', alpha=0.7)
    ax2.set_title('Issue Type Classification Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Total loss
    ax3.plot(epochs, history['train_total_loss'], 'b-', label='Train Total Loss', alpha=0.7)
    ax3.plot(epochs, history['val_total_loss'], 'r-', label='Val Total Loss', alpha=0.7)
    ax3.set_title('Total Loss')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Loss')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Accuracy
    ax4.plot(epochs, history['val_dept_acc'], 'g-', label='Dept Accuracy', alpha=0.7)
    ax4.plot(epochs, history['val_issue_acc'], 'orange', label='Issue Accuracy', alpha=0.7)
    ax4.set_title('Validation Accuracy')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Accuracy (%)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main training function"""
    
    # Configuration
    DATASET_PATH = "Dataset"
    BATCH_SIZE = 16  # Reduced for stability
    NUM_EPOCHS = 30
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("🚀 Municipal Complaint Classifier Training")
    print("=" * 60)
    print(f"Using device: {DEVICE}")
    
    # Load dataset
    image_paths, departments, issue_types = load_dataset(DATASET_PATH)
    
    if len(image_paths) == 0:
        print("❌ No images found! Please check your dataset structure.")
        return
    
    # Encode labels
    print("\n🏷️  Encoding labels...")
    dept_encoder = LabelEncoder()
    issue_encoder = LabelEncoder()
    
    dept_labels = dept_encoder.fit_transform(departments)
    issue_labels = issue_encoder.fit_transform(issue_types)
    
    # Save encoders
    with open('dept_encoder.pkl', 'wb') as f:
        pickle.dump(dept_encoder, f)
    with open('issue_encoder.pkl', 'wb') as f:
        pickle.dump(issue_encoder, f)
    
    num_departments = len(dept_encoder.classes_)
    num_issue_types = len(issue_encoder.classes_)
    
    print(f"Classes: {num_departments} departments, {num_issue_types} issue types")
    
    # Split dataset
    print("\n📊 Splitting dataset...")
    X_train, X_val, y_dept_train, y_dept_val, y_issue_train, y_issue_val = train_test_split(
        image_paths, dept_labels, issue_labels, 
        test_size=0.2, random_state=42, stratify=dept_labels
    )
    
    print(f"Train: {len(X_train)} samples, Validation: {len(X_val)} samples")
    
    # Get transforms
    train_transform, val_transform = get_transforms()
    
    # Create datasets
    train_dataset = MunicipalComplaintDataset(X_train, y_dept_train, y_issue_train, train_transform)
    val_dataset = MunicipalComplaintDataset(X_val, y_dept_val, y_issue_val, val_transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    
    # Create model
    print("\n🤖 Creating model...")
    model = MunicipalComplaintClassifier(num_departments, num_issue_types)
    model = model.to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Train model
    history = train_model(model, train_loader, val_loader, NUM_EPOCHS, DEVICE)
    
    # Plot results
    print("\n📈 Plotting training history...")
    plot_training_history(history)
    
    # Save final model
    print("\n💾 Saving final model...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'dept_encoder': dept_encoder,
        'issue_encoder': issue_encoder,
        'num_departments': num_departments,
        'num_issue_types': num_issue_types,
        'history': history
    }, 'final_municipal_classifier.pth')
    
    print("✅ Training completed successfully!")
    print("📁 Files saved:")
    print("  - best_municipal_classifier.pth (best model)")
    print("  - final_municipal_classifier.pth (final model)")
    print("  - dept_encoder.pkl & issue_encoder.pkl (label encoders)")
    print("  - training_history.png (training plots)")

if __name__ == "__main__":
    main()