# 只读导出知识库原本收录的第 04–13 课。缓存仅供构建，读者不依赖 PowerPoint。
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$out=Join-Path $env:LOCALAPPDATA 'DevBase\course-previews'
[void](New-Item -ItemType Directory -Force -Path $out)
$expected=@(40,39,31,45,49,43,50,52,39,42)
$app=New-Object -ComObject PowerPoint.Application
try {
    foreach($week in 2..11){
        $dir=Join-Path $root ('week{0:D2}' -f $week)
        $sources=@(Get-ChildItem -LiteralPath $dir -File -Recurse -Filter '*.pptx'|Where-Object { -not $_.Name.StartsWith('~$') })
        if($sources.Count -ne 1){throw "Expected one course deck under $dir"}
        $file=$sources[0]
        $dest=Join-Path $out ("a"+($week+2))
        [void](New-Item -ItemType Directory -Force -Path $dest)
        $deck=$app.Presentations.Open($file.FullName,-1,0,0)
        try{
            $count=$deck.Slides.Count
            if($count -ne $expected[$week-2]){throw "Check course matching: $count"}
            $height=[int][Math]::Round(1280*$deck.PageSetup.SlideHeight/$deck.PageSetup.SlideWidth)
            foreach($n in 1..$count){
                $target=Join-Path $dest ("$n.png")
                $old=Get-Item -LiteralPath $target -ErrorAction SilentlyContinue
                if($old -and $old.Length -gt 2000 -and $old.LastWriteTimeUtc -gt $file.LastWriteTimeUtc){continue}
                $slide=$deck.Slides.Item($n)
                try{$slide.Export($target,"PNG",1280,$height)}
                finally{[void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($slide)}
            }
            Set-Content -Path (Join-Path $dest "revision.txt") -Encoding ascii -Value (Get-FileHash -LiteralPath $file.FullName).Hash
            Write-Output "week $week, $count slides"
        } finally {
            $deck.Close()
            [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($deck)
        }
    }
} finally {
    [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($app)
}

