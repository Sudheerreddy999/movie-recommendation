$ErrorActionPreference = "Stop"

$extensions = @(
    "ms-python.python",
    "ms-python.vscode-pylance",
    "ms-toolsai.jupyter",
    "ritwickdey.LiveServer"
)

foreach ($extension in $extensions) {
    code --install-extension $extension --force
}

Write-Host "VS Code extensions installed."
