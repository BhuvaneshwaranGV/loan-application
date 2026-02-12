Write-Host "🚀 Starting LoanAI System..." -ForegroundColor Green

# Check Docker
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Error "Docker is not installed or not in PATH."
    exit 1
}

# Navigate to project
Set-Location -Path "c:\Users\gvbhu\OneDrive\Desktop\Loan AI\loanai-system"

# Run Docker Compose
Write-Host "Building and starting services... (This may take a few minutes)" -ForegroundColor Cyan
docker-compose up --build -d

if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ System Deployed Successfully!" -ForegroundColor Green
    Write-Host "------------------------------------------------"
    Write-Host "Frontend:  http://localhost:3000" -ForegroundColor Yellow
    Write-Host "Backend:   http://localhost:8080" -ForegroundColor Yellow
    Write-Host "ML Service: http://localhost:5000" -ForegroundColor Yellow
    Write-Host "Dashboard: http://localhost:3000/dashboard" -ForegroundColor Yellow
    Write-Host "------------------------------------------------"
    Write-Host "Logs are running in background. To view logs: docker-compose logs -f"
} else {
    Write-Error "Failed to start services."
}
