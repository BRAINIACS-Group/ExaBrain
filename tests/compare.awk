# Compares the data rows of two comma-separated tables (reference, result). Only as many rows as the
# reference has are compared. Passes if |x - ref| <= atol + rtol*|ref| for every value.
BEGIN { FS = "," }
/^[ \t]*#/ || /^[ \t]*$/ { next }
FNR == NR { n++; ncol[n] = NF; for (j = 1; j <= NF; j++) ref[n, j] = $j; next }
m < n {
  m++
  if (NF != ncol[m]) { printf "row %d: %d columns, expected %d\n", m, NF, ncol[m]; bad++ }
  for (j = 1; j <= ncol[m]; j++) {
    gsub(/[ \t\r]/, "", $j); r = ref[m, j]; gsub(/[ \t\r]/, "", r)
    if (r == "" && $j == "") continue
    d = $j - r; if (d < 0) d = -d; a = r + 0; if (a < 0) a = -a
    if ($j !~ /^[-+]?[0-9.]+([eE][-+]?[0-9]+)?$/ || d > atol + rtol * a) {
      printf "row %d, column %d: %s, reference %s\n", m, j, $j, r; bad++ }
  }
}
END {
  if (n == 0)  { print "FAILED: empty reference"; exit 1 }
  if (m < n)   { printf "FAILED: %d of %d rows found\n", m, n; exit 1 }
  if (bad > 0) { printf "FAILED: %d deviations\n", bad; exit 1 }
  printf "PASSED: %d rows agree with the reference\n", n
}
