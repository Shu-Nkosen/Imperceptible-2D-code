# 専攻科予稿（outline-ac / jsarticle）用: upLaTeX + dvipdfmx → PDF
$latex = 'uplatex %O -synctex=1 -interaction=nonstopmode %S';
$bibtex = 'upbibtex';
$dvipdf = 'dvipdfmx %O -o %D %S';
$makeindex = 'mendex %O -o %D %S';
$pdf_mode = 3;
$dvi_mode = $pdf_mode;
$recorder = 1;
$max_repeat = 5;

# 中間ファイルは tex/ 内に集約
$out_dir = '.build';
$aux_dir = '.build';

# エンコーディング（日本語 TeX 向け）
$ENV{'LANG'} = 'C';