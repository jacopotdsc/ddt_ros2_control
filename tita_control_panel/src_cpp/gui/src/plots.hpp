// Telemetry of the last window_s seconds: one axis per quantity, x = seconds before now.
#pragma once

#include <deque>
#include <utility>
#include <vector>

#include <QJsonObject>
#include <QWidget>

namespace panel
{
using History = std::deque<std::pair<double, QJsonObject>>;  // (time, telemetry line), oldest first

class Plots : public QWidget
{
public:
  explicit Plots(double window_s, QWidget * parent = nullptr);
  void updatePlots(const History & history);

protected:
  void paintEvent(QPaintEvent * event) override;

private:
  struct Series
  {
    QString key, legend, colour;
    bool dashed;
  };
  struct Axis
  {
    QString title;
    std::vector<Series> series;
    double low = -0.055, high = 0.055;
  };
  double window_s_;
  std::vector<Axis> axes_;
  History history_;
  double drawn_at_ = 0;
};
}  // namespace panel
