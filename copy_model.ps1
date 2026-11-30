$ErrorActionPreference = 'Stop'
$source = 'C:\music-recommendation\train\model_data_finetuned_v5_3'
$target = Join-Path $PSScriptRoot 'train\model_data_final'
$files = @('catalog.json','embeddings.pt','han.pt','song_vectors.pt','word_to_id.json','manifest.json','word2vec.manifest.json')
foreach ($f in $files) { if (!(Test-Path (Join-Path $source $f))) { throw "Missing: $f" } }
foreach ($f in $files) { Copy-Item (Join-Path $source $f) (Join-Path $target $f) -Force }
foreach ($f in @('collection_report.json','vector_report.json','finetune_report.json')) { if (Test-Path (Join-Path $source $f)) { Copy-Item (Join-Path $source $f) (Join-Path $PSScriptRoot 'results') -Force } }
Write-Host 'Final model copied. Original files unchanged.'
