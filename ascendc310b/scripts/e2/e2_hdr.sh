set +u
f=/usr/local/Ascend80/ascend-toolkit/8.0.RC1/aarch64-linux/tikcpp/tikcfw/impl/kernel_utils.h
echo "=== BrcbRepeatParams (1318-1360) ==="
sed -n '1318,1362p' "$f"
echo "=== DataCopyParams (2160,2215) ==="
sed -n '2160,2215p' "$f"
