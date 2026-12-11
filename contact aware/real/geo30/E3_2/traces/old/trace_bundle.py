"""Embedded original CSVs from uploaded raw_geometry_four_worker_.zip.
The bytes are zlib-compressed Base64 to keep this Git tree lightweight.
Run python3 traces/trace_bundle.py to restore the EXACT uploaded CSV files.
These are orbital-geometry feasible links, NOT CPD-designed terminal allocations.
"""
import base64,zlib,pathlib,csv
PAYLOADS = {
  "3h": "eNqt2E1vGjEQBuB7pf6TxbLHHzNzbNN7D+0dbWDVIhGIFtQq/74jkjXpzlbq2o4U4PTotdc2r7nshlM/Hs7bw767jLtuf7l21+3l2o/yKp+G017e+1/94dg/Hodu7K/D9vH50j2P5+ftfjj2L9uny8cPX788fB5Ou5+bB+s2Y/9782M4Pw3X8aX79un7xlor/3z/7Gxnje2cJSuv8j79dcGQd34diBsLfAOJTAq+s93NL1HeBOfIm2jd3+GSgeRTCZs94EjGea7JmI1gIxhmXEgZSuDsRQI0ycealNlIDGACh3lK5wBL4OxRYpR5gKrnPRmM7GTsraYyc7clXhyQbssabJAgroaZCAeRjSOYj5OAStjMeYveYMSajNkIDmQbIuuQEUvg7EUO3kD0NSmzkZhlG2LUKdGVwNkjciDzUBNyIpiSbEJ0CxlDiXv3Vq9rOfPfq/Xnfwbv578MmhOUxXo7qF8FZ2WcRH5hBaYidvKASA6vSDUZs+HZo/FL++Q/n+4Mzl7EKKdXDDUps5HISiRMCymhBM4eJXAyDzUhJ4ITJhk5tHred698n7w7/8GbYF0NMxHOBjIYZgubDGOiEjd73jIYYqwJmQ3Pjgx4XkgZi+DJi7K5jSzzmpTZSEho0M8WNhuLEErg7MlB4WQeakJOBKeIMnJoNZN3b93Cft0W8y+AtX1dK036umYr+rrGGvV1DVf0dY016usarujrC8+7SV/XbmFfn0HTvXZlDdFKkxqywJbXEI01qiEarqghGmtUQzRcXkO01aaGaLe0hryX7jWkoq6/IvPjf/W9VjNN7rWarbjXaqzRvVbDFfdajTW612q4/F6rrTb3Wu2W3mtn0tv5v7qva6ZNX9duRV/XWKO+vgCX93WNNerrGi7v69pq09e1W9PXSf++8u9vgD8R5/Fw",
  "6h": "eNqt2k1vGzkMBuD7Av0nY0Gkvqhjt3vfQ3s33MTYDZAmgW206L9f1u5o3BGx6IgskCanB7Q04jCvcn44vhxOT6/7p8fpfHqYHs+X6bI/Xw4n/p9/Or488vfD18PT8+Hz83E6HS7H/ee38/R2en3bPx6fD9/3X87v/vj7rw9/Hl8e/t198LA7Hb7t/jm+fjleTt+nj+8/7bz3/FWXn8FP3vkJIXs/wQR+/jdFRwHCNrDsPNYrSORyDJOfrv6I8lMAoOCSh1+Lyw5zyCNs87AmchCqpsZmRJ/Q1VqEKuMI3LxEWFwOSVNlM3JFdLHGdZUAWEbg5lGuhdcBVfs9G7VU4M9utZSNg5Szy0iaIhcEMGdwkbLZg7mAMQbeFIyqShsCKQXvKgWrbb8DS/CJlwNUlTYEKHrPSyAsKQ7Js4ceSuLPq9r7BUHeq+pqyf2Kju39At4a8XCVdOvmPvKagYaZCcBUHRCuPykhjbCNC74EV1LR1NiMCMgvi1L7IlMZgZuXagwOU9BU2YxcK78sSuqrLDACN48IkNdBU+RMVMr8qigg1BhH3MWDTOgwqjZ8QbhzBX5bZBK2PI89mA2MKYErUbXpC8IvDM9vjCxt+1ilC1gigtO8JmgxuFcWbmBZ2Ppch+QGIrc470rIuoY0Iwgh8vsiFavjvoDbuy/Pz/esfpZu4DJL89GsGcfKmmeLqwCeTyP1g8BvH5o1O3tIfC5jIk2NzQiVT2KQuvlv9qAV3LxU+EzWFDVVNiMTn0LqRwCuEkfg5hFPQrwOmiJnomY+gaGg1X4vHkQ+jHVjN18/PQ3hqYAPIEndnMYe9+bxEMwT4MZmvuYaAilCciFHoUmWIXoBCyKPgBt/H11zDeEZi7jrSO08jVXaQORGV13c2M7Xp70hyL9TRRf6ds4dqw7RDVS087thGoOLHjTMTICPdBsK7j8p/Rj8acRtXvAVHdWiKbIZoQI5DFWoMg3Bs5d4Rx13Y02VzciFynUc+KXK6nzBOAI3j99nwOugKXImKs8U/MnRaiUXD4oHF0i14QvC/RKzK0hmD+YCxlT8dUbQVNoQSKFmhxittv0OLDH665ygqbQh3C9z4iUAYU3DEN1A9HxWr7OCpic1hPtlSA6h9GsahtZ0ATc24Fv/Xs/TW6PkXjGJkntWESX3mFGU3MOKKLnHjKLkHlZEycJ+m0TJvauIkqWnxyhKFmhNlCxwVlGyQGuiZIEzipIFWRElC4fdKkoW6NEoeUX9vBjcmj30ikn2ILDj2UOPGWUPPazIHnrMKHvo4fHsobdssofe1WQPwtNjlD1Ij7siexA4q+xBoDXZg8BZZQ8CrckehNNulT0I9Gj2cE/dZQ/jUfIN6bLprTeDPWNyM9izipvBHjO6Gexhxc1gjxndDPbw+M1gb9ncDPau5mZQeHqsbgalB1NxMyhwVjeDAq24GRQ0o5tBQdbcDEoNyehmUKBHbwZX1PxXdluj5J6xiZJ7VxEl95hRlCzA41FyjxlFyT08HiX3lk2U3LuaKFl4eqyiZIHWRMkCZxUlC7QmShY4qyhZoDVRstCTrKJkgdZEydT9JcX/zNP/Aa4RDO4=",
  "9h": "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"
}
EXPECTED={"3h":(10800,31.986009259259255),"6h":(21600,31.985986111111103),"9h":(32400,31.268882716049376)}
SATELLITES=("SAT-000-009","SAT-000-010","SAT-007-029","SAT-007-028")
def install():
    root=pathlib.Path(__file__).resolve().parent
    for label,b64 in PAYLOADS.items():
        folder=root/("raw_geometry_four_worker_"+label)
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/"directed_trace.csv"
        raw=zlib.decompress(base64.b64decode(b64))
        rows=list(csv.DictReader(raw.decode().splitlines()))
        expected_s=EXPECTED[label][0]
        edges={(r["src"],r["dst"]) for r in rows}
        assert edges=={(a,b) for a in SATELLITES for b in SATELLITES if a!=b}
        for a,b in edges:
            pairs=sorted((r for r in rows if r["src"]==a and r["dst"]==b),key=lambda r:float(r["t_start_s"]))
            assert abs(float(pairs[0]["t_start_s"]))<1e-6
            assert abs(float(pairs[-1]["t_end_s"])-expected_s)<1e-6
            assert all(abs(float(x["t_end_s"])-float(y["t_start_s"]))<1e-4 for x,y in zip(pairs,pairs[1:]))
        if path.exists() and path.read_bytes()!=raw:raise RuntimeError("Refusing to overwrite altered trace "+str(path))
        path.write_bytes(raw)
        print(label, len(rows), "intervals", path)
if __name__=="__main__":install()
