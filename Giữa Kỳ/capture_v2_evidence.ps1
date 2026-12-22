$out = "evidence_V2.txt"
"===== BANG CHUNG CAI DAT (V2) =====" | Out-File $out
"Thoi gian chup: $(Get-Date)" | Out-File $out -Append
"" | Out-File $out -Append

"--- 1. Commit hien tai ---" | Out-File $out -Append
git rev-parse --short HEAD | Out-File $out -Append
git log -1 --oneline | Out-File $out -Append
"" | Out-File $out -Append

"--- 2. Phien ban Python ---" | Out-File $out -Append
python --version | Out-File $out -Append
"" | Out-File $out -Append

"--- 3. Goi toddlerbot da cai (editable) ---" | Out-File $out -Append
pip show toddlerbot | Out-File $out -Append
"" | Out-File $out -Append

"--- 4. Thu vien JAX/PyTorch (xac nhan ban CPU) ---" | Out-File $out -Append
pip show jax jaxlib torch 2>&1 | Select-String "Name|Version" | Out-File $out -Append
"" | Out-File $out -Append

"--- 5. Cau hinh phan cung may ---" | Out-File $out -Append
(Get-CimInstance Win32_Processor).Name | Out-File $out -Append
(Get-CimInstance Win32_VideoController).Name | Out-File $out -Append
"" | Out-File $out -Append

"--- 6. Ket qua unit test (pytest) ---" | Out-File $out -Append
pytest tests/ 2>&1 | Out-File $out -Append

Write-Host "Da luu bang chung vao $out"