"""用本机 .NET SDK 编译并验证纯 C# 例子，不依赖 Unity，不下载程序包。"""
import os, subprocess, tempfile, shutil, re, json
from pathlib import Path

src=Path(__file__).resolve().parent
exe=Path(shutil.which('dotnet') or '')
if not exe.is_file():raise SystemExit('未安装 .NET SDK')
dots=exe.resolve().parent
def latest(home):
    return max((p for p in home.iterdir() if re.fullmatch(r'\d+\.\d+\.\d+',p.name)),key=lambda p:tuple(map(int,p.name.split('.'))))
sdk=latest(dots/'sdk')
refs=latest(dots/'packs'/'Microsoft.NETCore.App.Ref')
tfm=next((refs/'ref').glob('net*'))
with tempfile.TemporaryDirectory(prefix='devbase-csharp-') as tmp:
    dst=Path(tmp)
    env=dict(os.environ,DOTNET_CLI_TELEMETRY_OPTOUT='1',DOTNET_SKIP_FIRST_TIME_EXPERIENCE='1',DOTNET_CLI_HOME=str(dst))
    files=['InventoryModel','InventoryController','Machine','Search']
    cs=[src/'examples'/(name+'.cs') for name in files]+[src/'example-tests.cs']
    opts=['/langversion:9.0','/nologo','/target:exe','/out:checks.dll','/utf8output']+[f'/r:"{p}"' for p in tfm.glob('*.dll')]+[f'"{p}"' for p in cs]
    (dst/'setup.rsp').write_text('\n'.join(opts),'utf-8-sig')
    subprocess.run([exe,sdk/'Roslyn/bincore/csc.dll','@setup.rsp'],cwd=dst,env=env,check=True)
    (dst/'checks.runtimeconfig.json').write_text(json.dumps({'runtimeOptions':{'tfm':tfm.name,'framework':{'name':'Microsoft.NETCore.App','version':tfm.name[3:]+'.0'}}}))
    subprocess.run([exe,'checks.dll'],cwd=dst,env=env,check=True)
