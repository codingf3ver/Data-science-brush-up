# Deployment Guide

## Prerequisites

- AWS Account with appropriate permissions
- Docker installed locally
- Terraform (for infrastructure as code)
- AWS CLI configured

## Local Development

### 1. Setup Environment

```bash
# Clone repository
cd intelligent-doc-processing

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r backend/requirements.txt

# Copy environment variables
cp .env.example .env
# Edit .env with your credentials
```

### 2. Start Services

```bash
# Using Docker Compose (recommended)
docker-compose up --build

# Or manually
make dev
```

### 3. Verify Installation

```bash
# Check health
curl http://localhost:8000/health

# View API docs
open http://localhost:8000/api/v1/docs
```

## AWS Deployment

### Option 1: Using Terraform (Recommended)

#### 1. Configure AWS Credentials

```bash
aws configure
# Enter your AWS Access Key ID
# Enter your AWS Secret Access Key
# Enter your default region (e.g., us-east-1)
```

#### 2. Initialize Terraform

```bash
cd infrastructure/terraform
terraform init
```

#### 3. Review and Apply

```bash
# Review changes
terraform plan

# Apply infrastructure
terraform apply

# Note the output values (ALB DNS, etc.)
```

### Option 2: Manual AWS Setup

#### 1. Create S3 Bucket

```bash
aws s3 mb s3://doc-processing-bucket-$(date +%s)
```

#### 2. Create SQS Queue

```bash
aws sqs create-queue --queue-name doc-processing-queue
```

#### 3. Create RDS PostgreSQL

```bash
aws rds create-db-instance \
  --db-instance-identifier doc-processing-db \
  --db-instance-class db.t3.micro \
  --engine postgres \
  --master-username admin \
  --master-user-password YourPassword123 \
  --allocated-storage 20
```

#### 4. Create ECR Repository

```bash
aws ecr create-repository --repository-name doc-processing
```

#### 5. Build and Push Docker Image

```bash
# Authenticate Docker to ECR
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin \
  <account-id>.dkr.ecr.us-east-1.amazonaws.com

# Build image
docker build -f infrastructure/docker/Dockerfile.backend \
  -t doc-processing:latest backend/

# Tag image
docker tag doc-processing:latest \
  <account-id>.dkr.ecr.us-east-1.amazonaws.com/doc-processing:latest

# Push image
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/doc-processing:latest
```

#### 6. Create ECS Cluster

```bash
aws ecs create-cluster --cluster-name doc-processing-cluster
```

#### 7. Create Task Definition

```bash
aws ecs register-task-definition --cli-input-json file://task-definition.json
```

#### 8. Create ECS Service

```bash
aws ecs create-service \
  --cluster doc-processing-cluster \
  --service-name doc-processing-service \
  --task-definition doc-processing-task \
  --desired-count 2 \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[subnet-xxx],securityGroups=[sg-xxx],assignPublicIp=ENABLED}"
```

## Environment Variables for Production

Create a `.env.production` file:

```bash
APP_ENV=production
APP_DEBUG=False

AWS_ACCESS_KEY_ID=<your-key>
AWS_SECRET_ACCESS_KEY=<your-secret>
AWS_REGION=us-east-1
S3_BUCKET_NAME=doc-processing-bucket
SQS_QUEUE_URL=https://sqs.us-east-1.amazonaws.com/xxx/doc-processing-queue

OPENAI_API_KEY=<your-openai-key>

DATABASE_URL=postgresql://admin:password@<rds-endpoint>:5432/doc_processing

REDIS_URL=redis://<elasticache-endpoint>:6379/0

SECRET_KEY=<generate-strong-secret>
```

## Database Migration

```bash
# Run migrations
make migrate

# Create new migration
make migrate-create msg="add_new_table"
```

## CI/CD with GitHub Actions

The repository includes a GitHub Actions workflow that:

1. Runs tests on every push
2. Builds Docker image
3. Pushes to ECR (on main branch)
4. Updates ECS service

### Setup GitHub Secrets

Add these secrets to your GitHub repository:

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_REGION`
- `ECR_REPOSITORY`
- `ECS_CLUSTER`
- `ECS_SERVICE`

## Monitoring

### CloudWatch Logs

```bash
# View logs
aws logs tail /aws/ecs/doc-processing --follow
```

### CloudWatch Metrics

- CPU Utilization
- Memory Utilization
- Request Count
- Error Rate
- Processing Time

### Alarms

Set up alarms for:
- High error rate
- High response time
- Service down
- Queue depth

## Scaling

### Auto Scaling

```bash
# Register scalable target
aws application-autoscaling register-scalable-target \
  --service-namespace ecs \
  --scalable-dimension ecs:service:DesiredCount \
  --resource-id service/doc-processing-cluster/doc-processing-service \
  --min-capacity 2 \
  --max-capacity 10

# Create scaling policy
aws application-autoscaling put-scaling-policy \
  --service-namespace ecs \
  --scalable-dimension ecs:service:DesiredCount \
  --resource-id service/doc-processing-cluster/doc-processing-service \
  --policy-name cpu-scaling-policy \
  --policy-type TargetTrackingScaling \
  --target-tracking-scaling-policy-configuration file://scaling-policy.json
```

## Backup and Recovery

### Database Backups

```bash
# Automated backups are enabled by default in RDS
# Manual snapshot
aws rds create-db-snapshot \
  --db-instance-identifier doc-processing-db \
  --db-snapshot-identifier doc-processing-backup-$(date +%Y%m%d)
```

### S3 Backups

```bash
# Enable versioning
aws s3api put-bucket-versioning \
  --bucket doc-processing-bucket \
  --versioning-configuration Status=Enabled
```

## Troubleshooting

### Common Issues

1. **Service not starting**
   - Check CloudWatch logs
   - Verify environment variables
   - Check security group rules

2. **Database connection failed**
   - Verify RDS endpoint
   - Check security group inbound rules
   - Verify credentials

3. **S3 access denied**
   - Check IAM role permissions
   - Verify bucket policy

### Useful Commands

```bash
# Check ECS service status
aws ecs describe-services \
  --cluster doc-processing-cluster \
  --services doc-processing-service

# View task logs
aws logs tail /aws/ecs/doc-processing --follow

# Restart service
aws ecs update-service \
  --cluster doc-processing-cluster \
  --service doc-processing-service \
  --force-new-deployment
```

## Cost Optimization

1. Use Fargate Spot for non-critical workloads
2. Enable S3 lifecycle policies
3. Use RDS read replicas only when needed
4. Set up auto-scaling with appropriate thresholds
5. Use Reserved Instances for predictable workloads

## Security Best Practices

1. Use AWS Secrets Manager for sensitive data
2. Enable VPC flow logs
3. Use private subnets for databases
4. Enable CloudTrail for audit logging
5. Implement least privilege IAM policies
6. Enable S3 bucket encryption
7. Use WAF for API protection
