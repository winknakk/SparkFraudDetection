import org.apache.spark.sql.SparkSession
import org.apache.spark.ml.feature.VectorAssembler
import org.apache.spark.ml.classification.RandomForestClassifier
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator

object FraudDetector {
  def main(args: Array[String]): Unit = {
    
    // 1. สร้าง Spark Session
    val spark = SparkSession.builder()
      .appName("Fraud Detection M3")
      .getOrCreate()

    // 2. โหลดข้อมูล (อ้างอิงตามที่คุณเขียนในรูป) [cite: 765, 858]
    // หมายเหตุ: หากรันในเครื่องตัวเอง ให้เปลี่ยน path เป็นที่อยู่ไฟล์จริงๆ เช่น "data/transactions.csv"
    val data = spark.read.option("header", "true")
      .option("inferSchema", "true")
      .csv("hdfs://data/transactions.csv") [cite: 868, 877]

    // 3. เตรียม Features (Price และ Distance) [cite: 648, 667, 739]
    val assembler = new VectorAssembler()
      .setInputCols(Array("price", "distance")) [cite: 648, 667, 739, 785]
      .setOutputCol("features")
    
    val finalData = assembler.transform(data) [cite: 766]

    // 4. แบ่งข้อมูลสำหรับ Train และ Test (70/30) [cite: 786, 802, 859]
    val Array(trainingData, testData) = finalData.randomSplit(Array(0.7, 0.3))

    // 5. สร้างและฝึกฝนโมเดล Random Forest (ตัวที่แม่นยำที่สุด) [cite: 650, 912, 929]
    val rf = new RandomForestClassifier()
      .setLabelCol("label") // ชื่อคอลัมน์ที่เป็นเฉลย (0=ปกติ, 1=โกง) [cite: 786, 802, 862]
      .setFeaturesCol("features")
      .setNumTrees(10) [cite: 839, 861]

    val model = rf.fit(trainingData) [cite: 860]

    // 6. ทำนายผล [cite: 861]
    val predictions = model.transform(testData)

    // 7. วัดความแม่นยำ (Accuracy) [cite: 649, 668, 911, 914]
    val evaluator = new MulticlassClassificationEvaluator()
      .setLabelCol("label")
      .setPredictionCol("prediction")
      .setMetricName("accuracy")

    val accuracy = evaluator.evaluate(predictions)
    println(s"Test Accuracy = ${accuracy * 100}%") [cite: 912]
    
    spark.stop()
  }
}