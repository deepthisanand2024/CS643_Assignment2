# Docker Implementation - Wine Quality Prediction

A Docker-based wine quality prediction system that downloads ML models and datasets from AWS S3.

## 📁 Project Files

```
wine_prediction_docker/
├── Dockerfile
└── predict_local_docker.py
```

## 🐳 Dockerfile

```dockerfile
# Use a lightweight Python image
FROM python:3.9-slim

# Install required Python packages
RUN pip install --no-cache-dir boto3 pandas numpy scikit-learn joblib

# Set working directory inside container
WORKDIR /app

# Copy prediction script into container
COPY predict_local_docker.py /app/predict_local_docker.py

# Create temp directory for downloads
RUN mkdir -p /tmp

# Run the script when the container starts
ENTRYPOINT ["python", "/app/predict_local_docker.py"]
```

## 🐍 Python Script (predict_local_docker.py)

```python
import sys
import boto3
import pandas as pd
import joblib
from botocore.exceptions import NoCredentialsError, ClientError
import os

def download_from_s3(s3_path, local_path):
    """Download file from S3 to local path with comprehensive error handling"""
    try:
        # Parse S3 path
        s3_path = s3_path.replace("s3://", "")
        bucket, key = s3_path.split("/", 1)
        
        print(f"📥 Downloading s3://{bucket}/{key} -> {local_path}")
        
        # Create S3 client
        s3 = boto3.client('s3')
        
        # Check if file exists before downloading
        try:
            s3.head_object(Bucket=bucket, Key=key)
        except ClientError as e:
            if e.response['Error']['Code'] == '404':
                print(f"❌ File not found in S3: s3://{bucket}/{key}")
                sys.exit(1)
            else:
                raise
        
        # Download file
        s3.download_file(bucket, key, local_path)
        print(f"✅ Successfully downloaded to {local_path}")
        
    except NoCredentialsError:
        print("❌ AWS credentials not found!")
        print("Please ensure you have configured AWS credentials using one of these methods:")
        print("1. AWS CLI: aws configure")
        print("2. Environment variables: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY")
        print("3. IAM roles (if running on AWS)")
        print("4. Container credentials (CloudShell/ECS)")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error downloading from S3: {str(e)}")
        sys.exit(1)

def check_aws_credentials():
    """Check if AWS credentials are available and working"""
    try:
        # Try to create an STS client and get caller identity
        sts = boto3.client('sts')
        identity = sts.get_caller_identity()
        print(f"✅ AWS credentials found for account: {identity.get('Account', 'Unknown')}")
        print(f"   User/Role: {identity.get('Arn', 'Unknown')}")
        return True
    except NoCredentialsError:
        print("❌ No AWS credentials found")
        return False
    except Exception as e:
        print(f"⚠️  Credential check failed: {str(e)}")
        return False

def main():
    if len(sys.argv) != 3:
        print("Usage: python predict_local_docker.py <s3_model_path> <s3_data_path>")
        print("Example: python predict_local_docker.py s3://bucket/model.joblib s3://bucket/data.csv")
        sys.exit(1)
    
    model_s3 = sys.argv[1]
    data_s3 = sys.argv[2]
    
    print("🚀 Starting Wine Quality Prediction Pipeline")
    print(f"   Model: {model_s3}")
    print(f"   Data:  {data_s3}")
    
    # Check credentials first
    if not check_aws_credentials():
        print("\n🔧 Troubleshooting tips:")
        print("1. If using environment variables, make sure they are passed to Docker:")
        print("   docker run -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY ...")
        print("2. If using AWS CLI credentials, mount the credentials directory:")
        print("   docker run -v ~/.aws:/root/.aws:ro ...")
        print("3. If using CloudShell, use --network host and pass container credentials")
        print("4. Verify your credentials have S3 access permissions")
        sys.exit(1)
    
    # Set local paths
    local_model = "/tmp/model.joblib"
    local_data = "/tmp/input.csv"
    
    # Download files
    download_from_s3(model_s3, local_model)
    download_from_s3(data_s3, local_data)
    
    try:
        # Load model
        print("🤖 Loading machine learning model...")
        model = joblib.load(local_model)
        print(f"   Model type: {type(model).__name__}")
        
        # Load data
        print("📊 Loading dataset...")
        data = pd.read_csv(local_data)
        print(f"   Dataset shape: {data.shape}")
        print(f"   Columns: {list(data.columns)}")
        
        # Make predictions
        print("🔮 Making predictions...")
        predictions = model.predict(data)
        
        print(f"✅ Predictions complete!")
        print(f"   Shape: {predictions.shape}")
        print(f"   Unique values: {sorted(set(predictions))}")
        print(f"   First 10 predictions: {predictions[:10]}")
        
        # Optional: Save predictions
        output_df = data.copy()
        output_df['predicted_quality'] = predictions
        output_path = '/tmp/predictions.csv'
        output_df.to_csv(output_path, index=False)
        print(f"💾 Predictions saved to {output_path}")
        
        # Summary statistics
        print(f"\n📈 Prediction Summary:")
        print(f"   Total predictions: {len(predictions)}")
        for quality in sorted(set(predictions)):
            count = sum(predictions == quality)
            percentage = (count / len(predictions)) * 100
            print(f"   Quality {quality}: {count} wines ({percentage:.1f}%)")
        
    except Exception as e:
        print(f"❌ Error during prediction: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
```

## 🔨 Build Commands

```bash
# Build the Docker image
docker build --no-cache -t wine-predictor .
```

## 🚀 Run Commands

### For AWS CloudShell (Working Solution)

```bash
docker run --rm \
  --network host \
  -e AWS_CONTAINER_CREDENTIALS_FULL_URI \
  -e AWS_CONTAINER_AUTHORIZATION_TOKEN \
  -e AWS_REGION="us-east-1" \
  wine-predictor \
  s3://wine-quality-bucket-deepthi/wine_model_debug/wine_model_v9.joblib \
  s3://wine-quality-bucket-deepthi/ValidationDataset-1.csv
```

### For Standard AWS CLI

```bash
docker run --rm \
  -v ~/.aws:/root/.aws:ro \
  wine-predictor \
  s3://your-bucket/model.joblib \
  s3://your-bucket/data.csv
```

### For Environment Variables

```bash
docker run --rm \
  -e AWS_ACCESS_KEY_ID="your_access_key" \
  -e AWS_SECRET_ACCESS_KEY="your_secret_key" \
  -e AWS_DEFAULT_REGION="us-east-1" \
  wine-predictor \
  s3://your-bucket/model.joblib \
  s3://your-bucket/data.csv
```

## 📝 Example Output

```
🚀 Starting Wine Quality Prediction Pipeline
   Model: s3://wine-quality-bucket-deepthi/wine_model_debug/wine_model_v9.joblib
   Data:  s3://wine-quality-bucket-deepthi/ValidationDataset-1.csv

✅ AWS credentials found for account: 123456789012
   User/Role: arn:aws:sts::123456789012:assumed-role/CloudShellRole/CloudShellSession

📥 Downloading s3://wine-quality-bucket-deepthi/wine_model_debug/wine_model_v9.joblib -> /tmp/model.joblib
✅ Successfully downloaded to /tmp/model.joblib

📥 Downloading s3://wine-quality-bucket-deepthi/ValidationDataset-1.csv -> /tmp/input.csv
✅ Successfully downloaded to /tmp/input.csv

🤖 Loading machine learning model...
   Model type: RandomForestClassifier

📊 Loading dataset...
   Dataset shape: (100, 11)
   Columns: ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol']

🔮 Making predictions...

✅ Predictions complete!
   Shape: (100,)
   Unique values: [5, 6, 7, 8]
   First 10 predictions: [6 7 6 8 6 7 5 6 7 6]

💾 Predictions saved to /tmp/predictions.csv

📈 Prediction Summary:
   Total predictions: 100
   Quality 5: 15 wines (15.0%)
   Quality 6: 45 wines (45.0%)
   Quality 7: 30 wines (30.0%)
   Quality 8: 10 wines (10.0%)
```

## ⚠️ Key Implementation Notes

1. **CloudShell Requirement**: Use `--network host` to access container credentials
2. **Error Handling**: Comprehensive error checking for credentials and S3 access
3. **File Validation**: Checks if S3 objects exist before downloading
4. **Credential Types**: Supports multiple AWS credential methods
5. **Output**: Saves predictions to `/tmp/predictions.csv` inside container