import json
import numpy as np
from pathlib import Path
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

class EngineHealthClassifier:
    """
    Machine learning classifier for engine health detection.
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def load_features(self, *json_files):
        """Load features from one or more JSON files."""
        all_data = []
        
        for json_file in json_files:
            with open(json_file, 'r') as f:
                data = json.load(f)
                all_data.extend(data)
        
        print(f"Loaded {len(all_data)} samples from {len(json_files)} file(s)")
        return all_data
    
    def prepare_data(self, data):
        """Convert JSON data to feature matrix and labels."""
        # Extract feature names (excluding metadata)
        exclude_keys = ['filename', 'segment_id', 'label']
        self.feature_names = [k for k in data[0].keys() if k not in exclude_keys]
        
        # Build feature matrix
        X = []
        y = []
        filenames = []
        
        for sample in data:
            features = [sample[k] for k in self.feature_names]
            X.append(features)
            y.append(sample.get('label', 'unknown'))
            filenames.append(sample['filename'])
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"\nFeature matrix shape: {X.shape}")
        print(f"Features: {', '.join(self.feature_names)}")
        print(f"Classes: {np.unique(y)}")
        print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
        
        return X, y, filenames
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """Train the classifier."""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\nTraining samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest
        print("\nTraining Random Forest classifier...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=random_state,
            n_jobs=-1
        )
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        
        print("\n" + "="*60)
        print("TRAINING RESULTS")
        print("="*60)
        print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.3f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        # Feature importance
        self.plot_feature_importance()
        
        return X_train_scaled, X_test_scaled, y_train, y_test, y_pred
    
    def plot_feature_importance(self):
        """Plot feature importance."""
        if self.model is None:
            print("Model not trained yet!")
            return
        
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6))
        plt.title('Feature Importance')
        plt.bar(range(len(importances)), importances[indices])
        plt.xticks(range(len(importances)), 
                   [self.feature_names[i] for i in indices], 
                   rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
        print("\nFeature importance plot saved to: feature_importance.png")
        plt.close()
    
    def predict(self, features):
        """Predict engine health from features."""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        features = np.array(features).reshape(1, -1)
        features_scaled = self.scaler.transform(features)
        
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        return prediction, probabilities
    
    def predict_from_json(self, json_file):
        """Predict from a features JSON file."""
        data = self.load_features(json_file)
        X, _, filenames = self.prepare_data(data)
        X_scaled = self.scaler.transform(X)
        
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)
        
        # Aggregate predictions by filename
        results = {}
        for i, filename in enumerate(filenames):
            if filename not in results:
                results[filename] = {'predictions': [], 'probabilities': []}
            results[filename]['predictions'].append(predictions[i])
            results[filename]['probabilities'].append(probabilities[i])
        
        # Summary for each file
        print("\n" + "="*60)
        print("PREDICTION RESULTS")
        print("="*60)
        for filename, data in results.items():
            preds = data['predictions']
            probs = np.array(data['probabilities'])
            
            # Majority vote
            unique, counts = np.unique(preds, return_counts=True)
            majority = unique[np.argmax(counts)]
            
            # Average probability
            avg_prob = probs.mean(axis=0)
            
            print(f"\nFile: {filename}")
            print(f"  Segments analyzed: {len(preds)}")
            print(f"  Final prediction: {majority}")
            print(f"  Confidence: {avg_prob.max():.1%}")
            print(f"  Class probabilities: {dict(zip(self.model.classes_, avg_prob))}")
    
    def save_model(self, filepath):
        """Save trained model."""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"\nModel saved to: {filepath}")
    
    def load_model(self, filepath):
        """Load trained model."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        print(f"Model loaded from: {filepath}")

# Example usage
if __name__ == "__main__":
    classifier = EngineHealthClassifier()
    
    # Load features from both healthy and faulty datasets
    print("Loading feature data...")
    data = classifier.load_features(
        r"D:\aljaz\Documents\VROOM\features_healthy.json",
        r"D:\aljaz\Documents\VROOM\features_faulty.json"
    )
    
    # Prepare data
    X, y, filenames = classifier.prepare_data(data)
    
    # Check if we have multiple classes
    unique_labels = np.unique(y)
    if len(unique_labels) < 2:
        print("\n" + "="*60)
        print("WARNING: Only one class found in the data!")
        print("="*60)
        print("\nYou need both 'healthy' and 'faulty' labeled data to train a classifier.")
        print("\nNext steps:")
        print("1. Collect faulty engine audio samples")
        print("2. Convert them to WAV using the converter script")
        print("3. Process them with label='faulty':")
        print("   processor.process_directory(")
        print("       input_dir='path/to/faulty/wavs',")
        print("       output_file='features_faulty.json',")
        print("       label='faulty'")
        print("   )")
        print("4. Run this script again with both feature files")
    else:
        # Train the model
        classifier.train(X, y)
        
        # Save the model
        classifier.save_model(r"D:\aljaz\Documents\VROOM\engine_health_model.pkl")
        
        print("\n" + "="*60)
        print("Model training complete!")
        print("="*60)