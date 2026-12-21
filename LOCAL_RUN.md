# 电脑本地运行步骤

## 已能在本机打开？这是覆盖更新，不用重装环境

新版 `insurance-cltv.zip` 是样式更新包（换成 analytics portfolio 同款
风格，数据、模型、依赖都没变）：

1. 把 zip 解压到你现有的项目文件夹，覆盖同名文件。
2. **保留你已经能用的 `.venv`**，不要删除、不要重建。
3. `requirements.txt` 没有变化，**不需要重新 pip install**。
4. 按你之前成功的方式重新运行即可（双击 `start_windows.bat`，或在
   Anaconda Prompt 里激活 `.venv` 后 `streamlit run app.py`）。

下面的全新安装步骤只适用于第一次安装；老 Anaconda 的排查放在最后的附录。

## 全新安装：一键启动

1. 安装 Python 3.11 或 3.12（本项目需要 Python 3.11+，`streamlit>=1.46` 在 3.8 等老版本上装不上）：https://www.python.org/downloads/
   - Windows 安装时务必勾选 **Add python.exe to PATH**。
2. 解压 `insurance-cltv.zip`，打开解压出的 `insurance-cltv` 文件夹。
3. 双击启动脚本：
   - Mac：`start_mac.command`（若被系统拦截，右键 → 打开 → 打开）
   - Windows：`start_windows.bat`
4. 第一次会自动创建虚拟环境并安装依赖，需要几分钟；之后每次启动会快很多。
5. 浏览器会自动打开 http://localhost:8501 。没自动打开就手动复制这个地址。
6. 停止：在脚本窗口按 `Ctrl + C`。

## 手动运行（想看清每一步时）

在项目文件夹里打开终端。

Mac：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Windows（PowerShell）：

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

PowerShell 若报执行策略错误，先运行一次：

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

然后重新激活虚拟环境。或者改用命令提示符（cmd），激活命令是 `.venv\Scripts\activate.bat`。

## 附录：常见问题与老 Anaconda 排查

- **`python` / `py` 不是内部或外部命令**：Python 没装好或没加入 PATH，重装并勾选 Add to PATH。
- **电脑有 Anaconda 却提示 Python not found**：Anaconda 默认不把自己加入系统 PATH，这是正常现象，不用重装。`start_windows.bat` 会自动去常见 Anaconda/Miniconda 目录找 `python.exe`；若仍找不到，从开始菜单打开 **Anaconda Prompt**，在里面 `cd` 到项目文件夹后手动运行上面的手动步骤（Anaconda Prompt 里 `python` 是可用的）。
- **端口 8501 被占用**：换个端口 `streamlit run app.py --server.port 8502`，然后打开 http://localhost:8502 。
- **依赖安装失败**：先升级 pip：`python -m pip install --upgrade pip`，再重跑安装；确认 Python 是 3.11/3.12。
- **`No matching distribution found for streamlit>=1.46`，可用版本只到 1.40.x**：这是 Anaconda 自带 Python 太旧（多半是 3.8）的信号，pip 20.x 也印证了这一点。不要降级项目依赖，也不要升级 Anaconda base（会影响别的项目）。在 Anaconda Prompt 里、项目目录下，用 conda 在项目文件夹内建一个 Python 3.12 环境：
  ```bat
  deactivate
  rmdir /s .venv
  conda create -p .\.venv python=3.12 pip -y
  conda activate .\.venv
  python --version
  python -m pip install -r requirements.txt
  streamlit run app.py
  ```
  `conda create -p .\.venv` 把环境建在项目目录里，仍然与其它项目完全隔离。`rmdir /s .venv` 只删旧的空环境，确认当前目录是项目目录再运行。
- **页面打开是空白或一直转圈**：等终端出现 `Local URL: http://localhost:8501` 再刷新；首次加载要读打分产物，几秒到十几秒正常。
- **改了代码想刷新**：保存文件后 Streamlit 页面右上角会出现 Rerun，点它即可；改了数据/特征/模型则要先跑 `python scripts/train.py` 刷新产物。
