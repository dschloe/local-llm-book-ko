# Windows 서비스 등록 예시임. 이 실습에서는 실행하지 않음
# uvicorn은 스스로 Windows 서비스가 되지 못하므로 nssm이 대신 띄우고 지켜봄
$serviceName = "DocQaService"
$nssm = "C:\docqa\nssm.exe"
$python = "C:\docqa\.venv\Scripts\python.exe"
$appDir = "C:\docqa"
Write-Output "예시 명령: $nssm install $serviceName $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
Write-Output "예시 명령: $nssm set $serviceName AppDirectory $appDir"
Write-Output "실제 등록, 방화벽 변경, 시스템 설정 변경은 하지 않음"
