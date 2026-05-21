param(
    [int]$BackendReplicas = 1,
    [int]$WorkerReplicas = 1
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example"
}

docker compose up --build -d --scale "backend=$BackendReplicas" --scale "worker=$WorkerReplicas"
docker compose ps

Write-Host ""
Write-Host "UI:      http://localhost/"
Write-Host "Swagger: http://localhost/api/docs"
