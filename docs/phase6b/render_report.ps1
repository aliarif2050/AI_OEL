$ErrorActionPreference = 'Stop'
$source = Join-Path $PSScriptRoot 'CS370_AI_OEL_Lab_Report.docx'
$target = [System.IO.Path]::ChangeExtension($source, '.pdf')
$word = New-Object -ComObject Word.Application
$doc = $null
try {
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($source, $false, $true)
    $doc.Repaginate()
    $doc.ExportAsFixedFormat($target, 17)
    "Rendered $($doc.ComputeStatistics(2)) pages with Word $($word.Version)."
}
finally {
    if ($null -ne $doc) {
        $doc.Close(0)
    }
    $word.Quit()
}
