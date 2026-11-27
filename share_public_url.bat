@echo off
title FreshHarvest AI - Instant Public Sharing Link
echo =====================================================================
echo    FreshHarvest AI: 1-Click Instant Public HTTPS Sharing Tunnel
echo =====================================================================
echo.
echo Make sure app.py is running on your PC (http://localhost:5000).
echo Creating free, secure public HTTPS URL...
echo.
npx --yes localtunnel --port 5000
pause
