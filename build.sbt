name := "FraudDetectionM3"
version := "0.1"
scalaVersion := "2.11.8" // ต้องตรงกับที่งานวิจัยใช้ 

// ดึง Library Spark MLlib มาใช้งาน [cite: 647, 709]
libraryDependencies ++= Seq(
  "org.apache.spark" %% "spark-core" % "2.1.0",
  "org.apache.spark" %% "spark-sql"  % "2.1.0",
  "org.apache.spark" %% "spark-mllib" % "2.1.0"
)