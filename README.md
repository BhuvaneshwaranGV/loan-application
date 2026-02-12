# Loan AI System - Deployment Guide

This project contains a full-stack Loan Approval System with:
1.  **Frontend**: React (Vite + Tailwind) - Port 3000
2.  **Backend**: Java Spring Boot - Port 8080
3.  **ML Service**: Python XGBoost - Port 5000
4.  **Database**: PostgreSQL - Port 5432

## Prerequisites
- Docker Desktop installed and running.

## How to Run

### Option 1: One-Click Script (Windows)
1.  Open PowerShell in this directory.
2.  Run: `.\run-loanai.ps1`

### Option 2: Manual
1.  Navigate to the `loanai-system` directory:
    ```bash
    cd loanai-system
    ```
2.  Build and Start:
    ```bash
    docker-compose up --build -d
    ```

## Accessing the System

- **Frontend UI**: [http://localhost:3000](http://localhost:3000) (Apply for loans here)
- **Admin Dashboard**: [http://localhost:3000/dashboard](http://localhost:3000/dashboard) (View stats and approve/reject)
- **Backend API**: [http://localhost:8080/api/loans](http://localhost:8080/api/loans)
- **ML Metrics**: [http://localhost:5000/metrics](http://localhost:5000/metrics)

## Troubleshooting
- If services fail to start, check logs: `docker-compose logs -f`
- Ensure ports 3000, 8080, 5000, and 5432 are free.
