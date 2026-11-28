#include "plots.hpp"

#include <cmath>

#include <QPainter>
#include <QPainterPath>

#include "common.hpp"

namespace panel
{
namespace
{
// "nice" ticks (1, 2, 2.5, 5 x 10^k) between low and high, about `count` of them
std::vector<double> ticks(double low, double high, int count)
{
  std::vector<double> out;
  double span = high - low;
  if (!(span > 0)) {
    return out;
  }
  double raw = span / count;
  double magnitude = std::pow(10.0, std::floor(std::log10(raw)));
  double step = magnitude * 10;
  for (double m : {1.0, 2.0, 2.5, 5.0, 10.0}) {
    if (raw <= m * magnitude) {
      step = m * magnitude;
      break;
    }
  }
  for (double t = std::ceil(low / step - 1e-9) * step; t <= high + step * 1e-9; t += step) {
    out.push_back(std::abs(t) < step * 1e-9 ? 0.0 : t);
  }
  return out;
}

// tick label like matplotlib: typographic minus sign
QString tickLabel(double value, int decimals)
{
  return fixed(value, decimals).replace('-', QChar(0x2212));
}

// matplotlib "--" line: dashes 3.7, gaps 1.6 (in line widths)
QPen linePen(const QString & colour, bool dashed)
{
  QPen pen(QColor(colour), 1.6);
  if (dashed) {
    pen.setDashPattern({3.7, 1.6});
  }
  pen.setCapStyle(Qt::FlatCap);
  return pen;
}

int decimals(const std::vector<double> & values)
{
  for (int d = 0; d <= 6; ++d) {
    bool ok = true;
    for (double v : values) {
      if (std::abs(v * std::pow(10, d) - std::round(v * std::pow(10, d))) > 1e-6) {
        ok = false;
      }
    }
    if (ok) {
      return d;
    }
  }
  return 6;
}
}  // namespace

Plots::Plots(double window_s, QWidget * parent)
: QWidget(parent), window_s_(window_s)
{
  axes_ = {{"vx [m/s]", {{"vx_cmd", "command", ORANGE, true}, {"vx_meas", "measured", BLUE, false}}},
           {"wz [rad/s]", {{"wz_cmd", "command", ORANGE, true}, {"wz_meas", "measured", BLUE, false}}},
           {"COM height [m]", {{"com_z_cmd", "command", ORANGE, true}, {"com_z_mpx", "MPX", BLUE, false}}},
           {"attitude [°]", {{"roll_deg", "roll", GREEN, false}, {"pitch_deg", "pitch", YELLOW, false}}}};
  setMinimumHeight(200);
}

void Plots::updatePlots(const History & history)
{
  history_ = history;
  drawn_at_ = now();
  for (auto & axis : axes_) {
    bool any = false;
    double low = 0, high = 0;
    for (const auto & s : axis.series) {
      for (const auto & [t, d] : history_) {
        QJsonValue v = d.value(s.key);
        if (!v.isDouble() || std::isnan(v.toDouble())) {
          continue;
        }
        double x = v.toDouble();
        low = any ? std::min(low, x) : x;
        high = any ? std::max(high, x) : x;
        any = true;
      }
    }
    if (any) {
      double margin = std::max({0.05 * (high - low), high - low < 0.04 ? 0.02 : 0.0, 1e-3});
      axis.low = low - margin;
      axis.high = high + margin;
    }
  }
  update();
}

void Plots::paintEvent(QPaintEvent *)
{
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing);
  p.fillRect(rect(), QColor(CARD));
  QFont title_font = font(), tick_font = font(), legend_font = font();
  title_font.setPointSizeF(9);
  tick_font.setPointSizeF(8);
  legend_font.setPointSizeF(7);
  QFontMetrics tick_metrics(tick_font), title_metrics(title_font);

  const int n = static_cast<int>(axes_.size());
  const int left = 52, right = 19, top = 6, bottom = tick_metrics.height() * 2 + 10;
  const int header = title_metrics.height() + 4;  // title / legend line above each axis
  const double cell = double(height() - top - bottom) / n;
  const std::vector<double> x_ticks = ticks(-window_s_, 0, 6);

  for (int i = 0; i < n; ++i) {
    const Axis & axis = axes_[i];
    QRectF box(left, top + i * cell + header, width() - left - right, cell - header - 6);
    if (box.height() < 10) {
      continue;
    }
    p.fillRect(box, QColor(BG));
    auto x_px = [&](double x) { return box.left() + (x + window_s_) / window_s_ * box.width(); };
    auto y_px = [&](double y) { return box.bottom() - (y - axis.low) / (axis.high - axis.low) * box.height(); };

    // grid and tick labels
    std::vector<double> y_ticks = ticks(axis.low, axis.high, 4);
    int y_dec = decimals(y_ticks);
    p.setFont(tick_font);
    p.setPen(QPen(QColor(BORDER), 0.6));
    for (double y : y_ticks) {
      p.drawLine(QPointF(box.left(), y_px(y)), QPointF(box.right(), y_px(y)));
    }
    for (double x : x_ticks) {
      p.drawLine(QPointF(x_px(x), box.top()), QPointF(x_px(x), box.bottom()));
    }
    p.setPen(QColor(MUTED));
    for (double y : y_ticks) {
      QString label = tickLabel(y, y_dec);
      p.drawText(QRectF(0, y_px(y) - 8, left - 6, 16), Qt::AlignRight | Qt::AlignVCenter, label);
    }
    if (i == n - 1) {  // x labels only under the last axis
      int x_dec = decimals(x_ticks);
      for (double x : x_ticks) {
        QString label = tickLabel(x, x_dec);
        p.drawText(QRectF(x_px(x) - 30, box.bottom() + 3, 60, tick_metrics.height()), Qt::AlignHCenter, label);
      }
      p.drawText(QRectF(box.left(), box.bottom() + 3 + tick_metrics.height(), box.width(), tick_metrics.height()),
                 Qt::AlignHCenter, "s");
    }
    p.setPen(QPen(QColor(BORDER), 1));
    p.setBrush(Qt::NoBrush);
    p.drawRect(box);

    // title (left) and legend (right) above the axis
    p.setFont(title_font);
    p.setPen(QColor(MUTED));
    p.drawText(QRectF(box.left(), box.top() - header, box.width() / 2, header), Qt::AlignLeft | Qt::AlignVCenter,
               axis.title);
    p.setFont(legend_font);
    QFontMetrics legend_metrics(legend_font);
    double x = box.right();
    for (auto it = axis.series.rbegin(); it != axis.series.rend(); ++it) {
      int text_w = legend_metrics.horizontalAdvance(it->legend);
      x -= text_w;
      p.setPen(QColor(TEXT));
      p.drawText(QRectF(x, box.top() - header, text_w, header), Qt::AlignVCenter, it->legend);
      x -= 26;
      p.setPen(linePen(it->colour, it->dashed));
      double y = box.top() - header / 2.0;
      p.drawLine(QPointF(x, y), QPointF(x + 20, y));
      x -= 12;
    }

    // data
    p.save();
    p.setClipRect(box);
    for (const auto & s : axis.series) {
      p.setPen(linePen(s.colour, s.dashed));
      QPainterPath path;
      bool pen_down = false;
      for (const auto & [t, d] : history_) {
        QJsonValue v = d.value(s.key);
        if (!v.isDouble() || std::isnan(v.toDouble())) {
          pen_down = false;  // gap, as NaN in matplotlib
          continue;
        }
        QPointF point(x_px(t - drawn_at_), y_px(v.toDouble()));
        if (pen_down) {
          path.lineTo(point);
        } else {
          path.moveTo(point);
          pen_down = true;
        }
      }
      p.drawPath(path);
    }
    p.restore();
  }
}
}  // namespace panel
